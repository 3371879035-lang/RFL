"""Read stored decisions and both actually executed branches; never run a simulator or planner here."""
from pathlib import Path
import csv,gzip,hashlib,json,math
from itertools import combinations
import numpy as np

HERE=Path(__file__).resolve().parent; OUT=HERE/"run1"; A=HERE/"analysis1"
C=json.loads((HERE/"contract.json").read_bytes()); F=C["families"]
POL=("ordinary","always_b","static32","static8","learning");LEG=("v235_age","short4","v249")
sets=[(i,) for i in range(4)]+list(combinations(range(4),2))
MASK=np.array([sum(1<<i for i in s) for s in sets])
SUB=[[u for u in range(m) if (u&m)==u] for m in MASK]
BITS=(np.arange(16)[:,None]>>np.arange(4))&1
B=np.column_stack([np.zeros(16),BITS]+[(BITS[:,i]==v)&(BITS[:,j]==t) for i,j in combinations(range(4),2) for v in range(2) for t in range(2)]).astype(float)
P=np.array([1/3]+[1/12]*4+[1/72]*24);LG=np.array([math.lgamma(i+1) for i in range(61)])
rank=np.arange(16)/120.
def store(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,indent=2,allow_nan=False,ensure_ascii=False)
def savecsv(p,x):
    keys=list(dict.fromkeys(k for r in x for k in r))
    with p.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(x)
def encoding_hist(row):
    a=np.array(row)//2;y=np.array(row)%2
    return np.bincount(a,minlength=16),np.bincount(a,weights=y,minlength=16).astype(int)
def means(n,s):
    n,s=np.atleast_2d(n),np.atleast_2d(s)
    n1=(n@B).astype(int);s1=(s@B).astype(int)
    n0=n.sum(1,keepdims=True)-n1;s0=s.sum(1,keepdims=True)-s1
    logw=np.log(P)+LG[s0]+LG[n0-s0]-LG[n0+1]+LG[s1]+LG[n1-s1]-LG[n1+1]
    w=np.exp(logw-logw.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
    v0=(1.+s0)/(2.+n0);v1=(1.+s1)/(2.+n1)
    return (w*v0).sum(1,keepdims=True)+(w*(v1-v0))@B.T

def static_score(n,s):
    mu=means(n,s)[0]; n1=np.broadcast_to(n,(16,16)).copy()+np.eye(16,dtype=int)
    s0=np.broadcast_to(s,(16,16)).copy()
    l0=np.sort(means(n1,s0))@rank;l1=np.sort(means(n1,s0+np.eye(16,dtype=int)))@rank
    return mu,mu+32*((1.-mu)*l0+mu*l1-np.sort(mu)@rank)

def greedy(v,options,tie):
    opt=np.array(options);z=np.round(v[opt],12);best=opt[z==z.max()]
    return int(best[int(tie*len(best))])
def delta(p,f):return np.array([p[f^m]-max(p[f^t] for t in z) for m,z in zip(MASK,SUB)])
def avg(seq):return float(np.mean(seq))
def truth_terms(h,family):
    i,j=h["positions"];v,z=h["harmful_levels"];li=BITS[:,i]==v;lj=BITS[:,j]==z;lo=h["p_bad"];hi=h["p_good"]
    bad={"single":li,"either":li|lj,"joint":li&lj,"parity":li^lj,"null_noise":np.zeros(16,dtype=bool)}[family]
    p=np.full(16,(hi+lo)/2) if family=="null_noise" else np.where(bad,lo,hi)
    np.testing.assert_array_equal(p,h["probabilities"]);return p
def pick2(v,menus,tie):
    ii=np.arange(len(v));l=menus[:,0];r=menus[:,1];x=np.round(v[ii,l],12);z=np.round(v[ii,r],12)
    return np.where((x>z)|((x==z)&(tie<.5)),l,r)
def close_policy(v,a,expected):
    diff=(a!=expected)
    if diff.any():
        ii=np.where(diff)[0]
        assert np.max(np.abs(v[ii,a[ii]]-v[ii,expected[ii]]))<1.1e-12
    return int(diff.sum())

def process(path):
    with gzip.open(path,"rt",encoding="utf8") as f:d=json.load(f)
    source=(OUT/"decisions"/(path.name[:-8]+".json")).read_bytes()
    assert d["decision_sha"]==hashlib.sha256(source).hexdigest()
    dd=json.loads(source);sc=dd["decision"];fam=d["family"];seed=d["seed"]
    assert dd["family"]==fam and dd["seed"]==seed and dd["weights"]=="2a05807ca5310faa8d86ff2a5bbcb69538627c16690f5af0fcd464d69b1cf24e"
    prob=truth_terms(d["hidden"],fam);past=dd["real_history"];u=np.array(d["prefix_u"])
    assert len(past)==23 and all((x&1)==int(u[t]<prob[x>>1]) for t,x in enumerate(past))
    assert [x>>1 for x in past[:16]]==d["prefix_schedule"]
    cnt={}
    for c in past[:16]:
        if not(c&1):cnt[c>>1]=1+cnt.get(c>>1,0)
    f=max(cnt,key=cnt.get) if cnt else None;assert dd["focal"]==f
    R=len(d["reps"]);k=1+(f is not None);M=R*k
    mismatch=0
    n,s=encoding_hist(past[:16])
    for ix in range(16,23):
        v=means(n,s)[0];c=past[ix];ac=c>>1
        g=greedy(v,range(16),d["prefix_tie"][ix][4]);mismatch+=close_policy(v[None],np.array([ac]),np.array([g]))
        n[ac]+=1;s[ac]+=c&1
    mu,sv=static_score(n,s)
    rep0=d["reps"][0]["inputs"];g=int(sc["g"]);rg=greedy(mu,range(16),rep0["tie"][0][4]);mismatch+=close_policy(mu[None],np.array([g]),np.array([rg]))
    if k==2:
        b=sc["b"];bg=greedy(sv,[i for i in range(16) if i!=g],rep0["tie"][0][3]);mismatch+=close_policy(sv[None],np.array([b]),np.array([bg]))
        assert b!=g and abs(sc["static32"]-(sv[b]-sv[g]))<1e-10
        assert abs(sc["static8"]-(.75*(mu[b]-mu[g])+.25*(sv[b]-sv[g])))<1e-10
        assert abs(sc["dynamic"]-np.mean(sc["batch_gaps"]))<2e-12
        for p in ("static32","static8","learning"):
            assert sc["choices"][p]==int(round(sc["dynamic" if p=="learning" else p],12)>0)
    else:assert sc["b"] is None and not any(sc["choices"].values())

    nb=np.repeat(n[None],M,0);sb=np.repeat(s[None],M,0)
    roots=[];learn=[];fix=[];menus=[];ties=[];draw=[]
    for rec in d["reps"]:
        inp=rec["inputs"];assert len(rec["branches"])==k
        for j,z in enumerate(rec["branches"]):
            roots.append(z["root"]);assert z["root"]>>1==(g if j==0 else sc["b"])
            learn.append(z["learn"]);fix.append(z["fixed"]);menus.append(inp["menus"])
            ties.append(np.array(inp["tie"])[1:,4]);draw.append(inp["u"])
    roots=np.array(roots);learn=np.array(learn);fix=np.array(fix);menus=np.array(menus);ties=np.array(ties);draw=np.array(draw)
    ii=np.arange(M);assert np.all((roots%2)==(draw[:,0]<prob[roots//2]))
    nb[ii,roots//2]+=1;sb[ii,roots//2]+=roots%2
    fixed=means(nb,sb);true=delta(prob,f) if k==2 else None
    mae=np.zeros(M);hit=np.zeros(M)
    if k==2:
        for j,v in enumerate(fixed):
            ds=delta(v,f);ranked=np.lexsort((dd["diagnostic_tie"],-np.round(ds,12)))
            top=[i for i in ranked if round(ds[i],12)>0][:2]
            mae[j]=avg(abs(ds-true))
            hit[j]=any(true[i]>1e-12 for i in top)
    for t in range(32):
        lv=means(nb,sb)
        for rows,values in ((learn,lv),(fix,fixed)):
            action=rows[:,t]//2; y=rows[:,t]%2
            assert np.all((action[:,None]==menus[:,t]).any(1))
            assert np.all(y==(draw[:,t+1]<prob[action]))
            mismatch+=close_policy(values,action,pick2(values,menus[:,t],ties[:,t]))
        ar=learn[:,t]//2;nb[ii,ar]+=1;sb[ii,ar]+=learn[:,t]%2
    assert np.all(nb.sum(1)==56)
    cases=[];emp=[];first=[];hist23=sum(x&1 for x in past);pre7=sum(x&1 for x in past[16:])
    rmean=lambda x:np.mean(x.reshape(R,k),axis=0)
    rootavg=rmean(roots%2);depavg=rmean((learn%2).sum(1));fixavg=rmean((fix%2).sum(1))
    live=rootavg+depavg;fr=rootavg+fixavg
    effective=[rmean(prob[roots//2]+prob[z//2].sum(1)) for z in (learn,fix)]
    cnt_diag=k==2;repair=cnt_diag and max(true)>1e-12
    for p in POL:
        j=sc["choices"][p]
        cases.append(dict(family=fam,seed=seed,policy=p,probe=j,root=float(rootavg[j]),deploy=float(depavg[j]),paid=float(live[j]),
                          last40=float(live[j]+pre7),whole56=float(live[j]+hist23),fixed=float(fr[j]),
                          mae=float(rmean(mae)[j]) if cnt_diag else None,hit=float(rmean(hit)[j]) if repair else None,
                          inc=cnt_diag,repairable=repair))
        if d["legacy"]:
            dep=int((learn[j]%2).sum()); paid=(roots[j]%2)+dep
            first.append(dict(family=fam,seed=seed,policy=p,paid=int(paid),last40=int(paid+pre7),whole56=int(paid+hist23)))
    group=dict(family=fam,seed=seed,eligible=cnt_diag,probe=sc["choices"]["learning"],old=sc["choices"]["static32"],short=sc["choices"]["static8"])
    if cnt_diag:
        diff=float(live[1]-live[0]); diff_fr=float(fr[1]-fr[0])
        group.update(g=g,b=sc["b"],static=sc["static32"],dynamic=sc["dynamic"],correction=sc["correction"],
                     mc_se=sc["mc_se"],agree_batches=int((round(sc["batch_gaps"][0],12)>0)==(round(sc["batch_gaps"][1],12)>0)),
                     root_gap=float(rootavg[1]-rootavg[0]),deploy_gap=float(depavg[1]-depavg[0]),real=diff,real_fixed=diff_fr,
                     real_correction=diff-diff_fr,worldprob_gap=float(effective[0][1]-effective[0][0]),
                     worldprob_fixed_gap=float(effective[1][1]-effective[1][0]))
    for name,r in d["legacy"].items():
        rows=np.array(r["actual"]);assert len(rows)==56 and np.array_equal(rows[:16],past[:16])
        pu=np.r_[u,rep0["u"]];assert np.all((rows%2)==(pu<prob[rows//2]))
        for z,menu in zip(rows[24:],rep0["menus"]):assert int(z>>1) in menu
        assert r["weights"]==dict(v235_age="ef5c1b2eb825d5ec086965d60a0dfc8abbc2419ba42c759a56767511e83f7f38",
            v249="9702e58b623c557fe6b8994f9634d08e84233953f9c46586f0b9751b168469d9",
            short4="7a39ecc1b8b5775d77d4a878ffb6d5c992fae65862f5dbe2735e39c9d563f53c")[name]
        first.append(dict(family=fam,seed=seed,policy=name,paid=int(sum(rows[23:]%2)),last40=int(sum(rows[16:]%2)),whole56=int(sum(rows%2))))
    return cases,group,first,23+M*65+len(d["legacy"])*56,mismatch

def summarize(rows,keys):
    return {key:avg([r[key] for r in rows if r.get(key) is not None]) for key in keys if any(r.get(key) is not None for r in rows)}

def ci_strat(arrays,ix):
    # Missing/nonincident histories are excluded only for incident-specific measures.
    nums=0.;den=0.;va=[]
    for f,v in arrays.items():
        v=np.asarray(v,float);x=v[ix[f]];ok=np.isfinite(x)
        nums+=np.nansum(x,axis=1);den+=ok.sum(axis=1);va.extend(v[np.isfinite(v)])
    if len(va)==0:return None
    boot=nums[den>0]/den[den>0];v=np.asarray(va)
    return dict(mean=float(v.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),n=len(v),
                win=int((v>1e-12).sum()),tie=int((abs(v)<=1e-12).sum()),loss=int((v< -1e-12).sum()))
def arrby(job,ff,tab):
    return {f:np.array([job(r) for r in tab[f]],float) for f in ff}

def analysis(rows,groups,reference):
    tab={(r["seed"],r["policy"]):r for r in rows}
    by={f:sorted([r for r in groups if r["family"]==f],key=lambda r:r["seed"]) for f in F}
    rng=np.random.default_rng(251099)
    ix={f:rng.integers(0,len(by[f]),(6000,len(by[f]))) for f in F}
    summaries={};comparison={};mechanism={};refs={}
    allkeys=("probe","root","deploy","paid","last40","whole56","fixed","mae","hit")
    for name in ["all"]+F:
        ff=F if name=="all" else [name]
        rr=[v for v in rows if v["family"] in ff]
        summaries[name]={p:summarize([r for r in rr if r["policy"]==p],allkeys) for p in POL}
        refs[name]={p:summarize([r for r in reference if r["policy"]==p and r["family"] in ff],["paid","last40","whole56"]) for p in POL+LEG}
        comp={}
        for p,q in [("learning","ordinary"),("learning","static32"),("learning","always_b"),("learning","static8"),("static32","ordinary"),("static8","ordinary")]:
            sub={}
            for met in ("paid","root","deploy","mae","hit"):
                def value(r):
                    a=tab[r["seed"],p][met];b=tab[r["seed"],q][met]
                    return a-b if a is not None and b is not None else np.nan
                sub[met]=ci_strat(arrby(value,ff,by),ix)
            comp[p+"-"+q]=sub
        comparison[name]=comp
        records=[r for f in ff for r in by[f]]; eligible=[r for r in records if r["eligible"]]
        mm=dict(worlds=len(records),eligible=len(eligible))
        for label,condition in [("eligible",lambda r:True),("both_g",lambda r:r["old"]==r["probe"]==0),
                                  ("both_b",lambda r:r["old"]==r["probe"]==1),("old_b_new_g",lambda r:r["old"]>r["probe"]),
                                  ("old_g_new_b",lambda r:r["old"]<r["probe"])]:
            pool=[r for r in eligible if condition(r)];v=dict(n=len(pool))
            if pool:
                v.update(summarize(pool,["static","dynamic","correction","root_gap","deploy_gap","real","real_fixed","real_correction","mc_se",
                                           "agree_batches","worldprob_gap","worldprob_fixed_gap"]))
            mm[label+"_data"]=v
        stats={}
        metf={"pred_minus_actual_dynamic":lambda r:r["dynamic"]-r["real"],"pred_minus_actual_static":lambda r:r["static"]-r["real"],
              "sqerr_new_minus_old":lambda r:(r["dynamic"]-r["real"])**2-(r["static"]-r["real"])**2,
              "observed_ordinary_learning_change":lambda r:r["real_correction"],"predicted_change":lambda r:r["correction"],
              "correction_error":lambda r:r["correction"]-r["real_correction"]}
        for k,func in metf.items():stats[k]=ci_strat(arrby(lambda r:func(r) if r["eligible"] else np.nan,ff,by),ix)
        mm["forecast_metrics"]=stats
        mm["rmse_against_observed_replica_mean"]={m:float(np.sqrt(avg([(r[m]-r["real"])**2 for r in eligible]))) for m in ("static","dynamic")}
        # Equal-frequency arbitrary random placement of probes within each family's eligible world set.
        # The contract treats this as an evaluative diagnostic, not an executed extra arm.
        contrib=0.;count=0
        for f in ff:
            ef=[r for r in by[f] if r["eligible"]];rate=avg([r["probe"] for r in ef])
            contrib+=sum((r["probe"]-rate)*r["real"] for r in ef);count+=len(by[f])
        mm["targeting_vs_same_rate_random_wins_per_33"]=contrib/count
        mechanism[name]=mm
    return summaries,comparison,mechanism,refs

def main():
    A.mkdir()
    rows=[];groups=[];ref=[];ep=mis=0
    n=json.loads((OUT/"native.json").read_bytes())
    for p in sorted((OUT/"captures").glob("*.json.gz")):
        items,g,external,e,m=process(p);rows.extend(items);groups.append(g);ref.extend(external);ep+=e;mis+=m
    assert len(groups)==n["worlds"]==960 and ep==n["physical_episodes"]
    summary,comparisons,mech,refs=analysis(rows,groups,ref)
    store(A/"summary.json",summary);store(A/"paired.json",comparisons);store(A/"mechanism.json",mech);store(A/"legacy_subset.json",refs)
    savecsv(A/"world_policy.csv",rows);savecsv(A/"world_fork.csv",groups);savecsv(A/"reference_replica0.csv",ref)
    a=dict(physical_episodes_recounted=ep,primitive_steps_equivalent_from_four_bit_traces=4*ep,
           unique_worlds=len(groups),unique_paired_world_seed_units=960,stored_policy_world_rows=len(rows),
           compact_trace="stored plan bits are the four executed actions; deterministic intermediate observations implied by schema",
           closed_form_greedy_rounding_only_discrepancies=mis,world_replica_sets=n["worlds"]*C["replicas"],
           actual_root_executions=n["actual_roots"],actual_32_episode_continuations=2*n["actual_roots"],
           note="No planner or environment invoked by readout; 2x32 branches per actual chosen-root replay unit.")
    store(A/"audit.json",a);print(json.dumps(a),flush=True)
if __name__=="__main__":main()
