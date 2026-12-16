"""Offline evaluation of stored transitions and independent closed-form belief reconstruction. No policy runs."""
from itertools import combinations
from collections import Counter
import csv, gzip, json, math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"]+["direct"]
FAMS=C["worlds"]
SETS=[(i,) for i in range(4)]+list(combinations(range(4),2))
MASK=[sum(1<<i for i in s) for s in SETS]
SUB=[[u for u in range(16) if u!=m and (u&m)==u] for m in MASK]
IX=np.arange(16)
BITS=(IX[:,None]>>np.arange(4))&1
B=np.column_stack([np.zeros(16,dtype=int),BITS]+[(BITS[:,i]==z)&(BITS[:,j]==q) for i,j in combinations(range(4),2) for z in (0,1) for q in (0,1)]).astype(int)
PR=np.array([1/3]+[1/12]*4+[1/72]*24)
G=np.array([math.lgamma(i+1) for i in range(61)])
OLD_HASH={"v249":"9702e58b623c557fe6b8994f9634d08e84233953f9c46586f0b9751b168469d9","short4":"7a39ecc1b8b5775d77d4a878ffb6d5c992fae65862f5dbe2735e39c9d563f53c","v235_age":"ef5c1b2eb825d5ec086965d60a0dfc8abbc2419ba42c759a56767511e83f7f38"}
NEWHASH=json.loads((HERE/"run1/native.json").read_bytes())["factor_hash"]


def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)


def store(p,obj):
    with p.open("x",encoding="utf8") as f:json.dump(obj,f,indent=2,allow_nan=False,ensure_ascii=False)


def delta(p,f):
    return np.array([p[f^m]-max(p[f^t] for t in subs) for m,subs in zip(MASK,SUB)])


def check_belief(snap,actions,ys,focal,tie):
    acts,yy=np.array(actions),np.array(ys)
    bn=B[acts]
    n1=bn.sum(0); s1=yy@bn
    n=np.stack([len(acts)-n1,n1],axis=1)
    s=np.stack([yy.sum()-s1,s1],axis=1)
    logw=np.log(PR)+(G[s]+G[n-s]-G[n+1]).sum(1)
    w=np.exp(logw-logw.max()); w/=w.sum()
    p=(1+s[np.arange(29),B])/(2+n[np.arange(29),B])
    mu=p@w
    assert snap["real"]==len(acts)
    np.testing.assert_allclose(snap["weight"],w,atol=5e-13,rtol=0)
    np.testing.assert_allclose(snap["means"],mu,atol=5e-13,rtol=0)
    if focal is None:
        assert snap["delta"] is None and not snap["top"]
    else:
        ds=delta(mu,focal)
        np.testing.assert_allclose(snap["delta"],ds,atol=5e-13,rtol=0)
        # Use stored scores for ranking only, after independent closeness bound above.
        ranks=sorted(range(10),key=lambda k:(-round(snap["delta"][k],12),tie[k]))
        assert snap["top"]==[k for k in ranks if round(snap["delta"][k],12)>0][:2]


def truths(h,fam):
    i,j=h["positions"]; v,z=h["harmful_levels"]
    out=[]
    for a in range(16):
        flags=sum([((a>>i)&1)==v,((a>>j)&1)==z])
        bad=(bool(((a>>i)&1)==v) if fam=="single" else flags==2 if fam=="joint" else flags>=1 if fam=="either" else flags==1)
        out.append((h["p_good"]+h["p_bad"])/2 if fam=="null_noise" else h["p_bad"] if bad else h["p_good"])
    np.testing.assert_array_equal(out,h["probabilities"])
    return np.array(out)


def audit_world(d,ad):
    fam,seed=d["family"],d["seed"]; sch=d["schedule"]; h=d["evaluator"]; p=truths(h,fam)
    assert ad["family"]==fam and ad["seed"]==seed
    arms=d["arms"]+[ad]; assert [a["arm"] for a in arms]==ARMS
    assert len(set(sch["prefix"]))==2 and len(sch["menus"])==32
    prefix=sch["prefix"]; pu=h["uniforms"]; py=[int(p[z]>u) for z,u in zip(prefix,pu)]
    seen=Counter(a for a,y in zip(prefix,py) if not y)
    focal=max(seen,key=seen.get) if seen else None
    out=[]; logs=0
    for arm in arms:
        n=arm["arm"]; rec=arm["records"]; assert len(rec)==56 and focal==arm["focal"]
        assert arm["weights_before"]==arm["weights_after"]==OLD_HASH.get(n,NEWHASH)
        actions=[r["plan"] for r in rec]; y=[r["y"] for r in rec]
        assert actions[:16]==prefix and y[:16]==py
        for t,r in enumerate(rec):
            a=actions[t]; bits=BITS[a].tolist()
            assert (t<24 or a in sch["menus"][t-24]) and y[t]==int(p[a]>pu[t])
            assert len(r["events"])==4
            def x(j):return [0.,j/4,*[2*bits[k]-1 if k<j else 0 for k in range(3)]]
            for j,(src,b,fb,nxt,terminal) in enumerate(r["events"]):
                assert src==x(j) and nxt==x(j+1) and b==bits[j] and terminal==(j==3)
                assert fb==([y[t],1-y[t]] if terminal else [0,0])
                logs+=1
        row=dict(family=fam,seed=seed,arm=n,focal=focal,initial=np.mean(y[:16]),practice=np.mean(y[16:24]),
                 deploy=np.mean(y[24:]),paid=np.mean(y[16:]),whole=np.mean(y),distinct_practice=len(set(actions[16:24])))
        for e,s in arm["snapshot"].items():
            t=int(e);check_belief(s,actions[:t],y[:t],focal,sch["diagnostic"])
            if focal is not None:
                true=delta(p,focal); ds=np.array(s["delta"])
                top=s["top"]; repairable=bool(max(true)>1e-12)
                row.update({f"mae{t}":float(np.abs(ds-true).mean()),f"repairable":int(repairable),
                            f"max_est{t}":max(0.,float(max(ds))),f"any_pos{t}":int(bool(top)),
                            f"hit{t}":int(any(true[j]>1e-12 for j in top)) if repairable else None})
                if t==24:
                    directcount=sum((focal^MASK[j]) in actions[16:24] for j in top)
                    row["top_exact_tried"]=directcount;row["top_count"]=len(top)
        if n=="direct" and focal is not None:
            s=arm["direct"]; cand=s["candidate"]; m=s["mask"]
            assert s["discovery"]==actions[16:20] and s["confirm"]==[list(v) for v in zip(actions[20:24],y[20:24])]
            true=delta(p,focal); aid=MASK.index(m)
            tests={k:np.mean([w for k2,w in s["confirm"] if k2==k]) for k in set(actions[20:24])}
            assert set(tests)=={focal^v for v in [m]+SUB[aid]}
            observed=float(tests[cand]-max(val for k,val in tests.items() if k!=cand))
            assert s["d_test"]==observed and s["accept"]==(observed>0)
            special=0
            for j,menu in enumerate(sch["menus"]):
                if set(menu)=={focal,cand}:
                    special+=1;assert actions[24+j]==(cand if s["accept"] else focal)
            assert arm["special_menus"]==special
            effect=p[cand]-p[focal]
            row.update(nom_mask=m,accept=int(s["accept"]),true_minimal=float(true[aid]),
                       true_better=int(effect>1e-12),true_equal=int(abs(effect)<1e-12),true_worse=int(effect< -1e-12),
                       useful_minimal=int(true[aid]>1e-12),chosen_gain=float(effect),
                       adopted_gain=float(effect)*int(s["accept"]),special=special)
        out.append(row)
    return out,logs


def avg(rows,k):
    vals=[r[k] for r in rows if r.get(k) is not None]
    return float(np.mean(vals)) if vals else None


def summarize(rows):
    summ={}
    keys=["initial","practice","deploy","paid","whole","distinct_practice","mae16","mae24","hit16","hit24","max_est24","any_pos24",
          "adopted_gain","chosen_gain","true_minimal","accept","true_better","true_worse","true_equal","useful_minimal","special"]
    for fam in ["all"]+FAMS:
        summ[fam]={}
        for arm in ARMS:
            rr=[r for r in rows if (fam=="all" or r["family"]==fam) and r["arm"]==arm]
            group={k:avg(rr,k) for k in keys if any(r.get(k) is not None for r in rr)}
            group["worlds"]=len(rr);group["incidents"]=sum(r["focal"] is not None for r in rr)
            if any(r.get("repairable") is not None for r in rr): group["repairable"]=sum(r.get("repairable",0) for r in rr)
            if any("top_count" in r for r in rr):
                group["top_count"]=sum(r.get("top_count",0) for r in rr)
                group["top_exact_tried"]=sum(r.get("top_exact_tried",0) for r in rr)
            summ[fam][arm]=group
    return summ


def compare(rows):
    T={(r["family"],r["arm"],r["seed"]):r for r in rows}
    rng=np.random.default_rng(250991)
    ix={f:rng.integers(0,C["n"],(6000,C["n"])) for f in FAMS}
    out={}
    for who in ["info","value","direct"]:
        for ref in ["ordinary","random","balanced","v249","short4","v235_age"]:
            if who==ref:continue
            block={}
            for metric in ("paid","practice","deploy","mae24"):
                arrays={}; reps={}
                for j,f in enumerate(FAMS):
                    d=[]
                    for k in range(C["n"]):
                        seed=250001+1000*j+k
                        x=T[f,who,seed].get(metric); y=T[f,ref,seed].get(metric)
                        d.append(np.nan if x is None or y is None else x-y)
                    a=np.asarray(d);arrays[f]=a
                    if np.isfinite(a).any():reps[f]=np.nanmean(a[ix[f]],axis=1)
                if len(reps)<5:continue
                def stats(obs,boot):
                    v=obs[np.isfinite(obs)]
                    return dict(diff=float(v.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),
                                numerically_higher=int((v>1e-12).sum()),tie=int((abs(v)<=1e-12).sum()),lower=int((v< -1e-12).sum()),n=len(v))
                block[metric]={f:stats(arrays[f],reps[f]) for f in FAMS}
                pooled=np.concatenate([arrays[f] for f in FAMS])
                boot=np.nanmean(np.concatenate([arrays[f][ix[f]] for f in FAMS],axis=1),axis=1)
                block[metric]["all"]=stats(pooled,boot)
            out[who+"-"+ref]=block
    return out


def main():
    dest=HERE/"analysis1";dest.mkdir()
    rows=[]; steps=0; example=None
    pairs={}
    for j,fam in enumerate(FAMS):
        for k in range(C["n"]):
            seed=250001+1000*j+k;name=f"{fam}_{seed}.json.gz"
            d=read(HERE/"run1"/name);ad=read(HERE/"direct1"/name)
            rr,n=audit_world(d,ad);rows+=rr;steps+=n
            if example is None and fam=="joint" and rr[-1].get("repairable"):
                example=dict(family=fam,seed=seed,focal=ad["focal"],positions=d["evaluator"]["positions"],harmful_levels=d["evaluator"]["harmful_levels"],
                             p_good=d["evaluator"]["p_good"],p_bad=d["evaluator"]["p_bad"],direct=ad["direct"],
                             pre_top=ad["snapshot"]["16"]["top"],after_discovery_top=ad["snapshot"]["20"]["top"],
                             discovery=[[r["plan"],r["y"]] for r in ad["records"][16:20]],truth=rr[-1])
    assert len(rows)==2880 and steps==645120
    data=summarize(rows); diffs=compare(rows)
    direct=[r for r in rows if r["arm"]=="direct" and r["focal"] is not None]
    confirm={}
    for f in ["all"]+FAMS:
        rf=[r for r in direct if f=="all" or r["family"]==f]
        confirm[f]={}
        for tag,pred in [("all",lambda r:True),("better",lambda r:r["true_better"]),("equal",lambda r:r["true_equal"]),
                         ("worse",lambda r:r["true_worse"]),("minimal_useful",lambda r:r["useful_minimal"])]:
            t=[r for r in rf if pred(r)]
            confirm[f][tag]=dict(n=len(t),accepted=sum(r["accept"] for r in t))
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (dest/"per_seed.csv").open("x",newline="",encoding="utf8") as fp:
        w=csv.DictWriter(fp,keys);w.writeheader();w.writerows(rows)
    store(dest/"summary.json",data);store(dest/"paired.json",diffs);store(dest/"direct_confirmation.json",confirm)
    store(dest/"example.json",example)
    audit=dict(worlds=320,arms=9,arm_world_runs=len(rows),actual_episodes=steps//4,actual_primitive_steps=steps,
               true_outcome_and_legality_checks=steps//4,optimizer_steps=0,all_factor_snapshots_verified_closed_form=320*(5*2+3))
    store(dest/"audit.json",audit);print(json.dumps(audit))


if __name__=="__main__":main()
