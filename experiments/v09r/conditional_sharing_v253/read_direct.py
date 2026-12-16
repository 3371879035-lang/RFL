"""Independent readout; truth is used here only for verification and sign diagnostics."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import csv,gzip,hashlib,json,time
import numpy as np
from read_study import P,F,A,MS,ds,batchpost,get_truth,NETWORK
D=P/"direct1"; ROOT=P/"run1"/"data"; O=P/"direct_analysis2"
RULES=("history","updated","fresh_only","ordinary","anchor"); seed0=25378032
def choose(value,opts,u):
    v=np.round(value[opts],12);tie=np.array(opts)[v==v.max()]
    return int(tie[int(u*len(tie))])
def chronopost(codes,model):
    # Ordered likelihood arithmetic is part of the recorded tie convention. Also
    # check the values against the separately integrated complete-history fit.
    g,h,lp=NETWORK[model];lp=lp.copy()
    n=np.zeros((len(h),4),dtype=np.int64);s=n.copy()
    for v in codes:
        loc=g[v>>1];p=(1.+s[h,loc])/(2.+n[h,loc])
        lp+=np.log(p) if v%2 else np.log1p(-p)
        n[h,loc]+=1;s[h,loc]+=int(v%2)
    w=np.exp(lp-lp.max());w/=w.sum()
    mu=((1.+s[h,g])/(2.+n[h,g]))@w
    np.testing.assert_allclose(mu,batchpost(codes,model)[1],rtol=0,atol=2e-13)
    return mu
def put(p,v):
    with (O/p).open("x",encoding="utf8") as s:json.dump(v,s,ensure_ascii=False,allow_nan=False,indent=2)
def read():
    rows=[];diag=[];n=0;t=time.perf_counter()
    for path in sorted((D/"data").glob("*.gz")):
        with gzip.open(path,"rt",encoding="utf8") as z:d=json.load(z)
        source=ROOT/path.name;assert hashlib.sha256(source.read_bytes()).hexdigest()==d["source_sha256"]
        with gzip.open(source,"rt",encoding="utf8") as z:o=json.load(z)
        fam,seed,anchor=d["family"],d["seed"],d["focal"]
        prob=get_truth(fam,o["truth"]);pre=np.array(d["observed24"]);rt=d["inputs"];u=np.array(d["practice_u"]);vv=np.array(d["verify_u"])
        assert len(pre)==24 and all(np.array_equal(pre,np.r_[o["common"],o["reps"][0]["arms"]["balanced"][a]["raw"][:8]]) for a in A)
        for model,r in d["arms"].items():
            sl=r["slate"];op=sorted(set(sl)); b=np.array(r["balanced"]);g=np.array(r["greedy"])
            prior=chronopost(pre,model);s=np.round(ds(prior,anchor),12)
            ix=[j for j in np.lexsort((rt["order"],-s)) if s[j]>0][:2]; want=[anchor]+[anchor^MS[j] for j in ix]+[anchor]*(2-len(ix))
            assert sl==want and np.array_equal(b>>1,np.array(sl)[rt["slots"]]) and set(g>>1)<=set(op)
            for yy in (b,g):assert np.array_equal(yy%2,u<prob[yy>>1])
            val={}
            for pk,raw in r["validation"].items():
                q=int(pk);z=np.array(raw)
                assert np.all((z>>1)==q) and np.array_equal(z%2,vv<prob[q]);val[q]=(z%2).mean()
            new=chronopost(np.r_[pre,b],model);greedy=chronopost(np.r_[pre,g],model)
            ns=np.bincount(b>>1,minlength=16);ys=np.bincount(b>>1,weights=b%2,minlength=16)
            choices={"history":choose(prior,op,rt["tie"]),"updated":choose(new,op,rt["tie"]),"fresh_only":choose((1+ys)/(2+ns),op,rt["tie"]),"ordinary":choose(greedy,op,rt["tie"]),"anchor":anchor}
            assert choices==r["choice"]
            for key,q in choices.items():
                trial=g if key=="ordinary" else b; succ=(trial%2).sum()
                rows.append(dict(family=fam,world=seed,model=model,rule=key,practice18=float(succ/18),held24=val[q],paid42=(succ+24*val[q])/42,expected_held=float(prob[q]),action=q))
            q0,q1=choices["history"],choices["updated"]; change=float(prob[q1]-prob[q0])
            diag.append(dict(family=fam,world=seed,model=model,suggestions=len(ix),changes=q1!=q0,better=change>0,worse=change<0,neutral_changed=q1!=q0 and change==0,
                             candidate_better_anchor=bool(ix and np.max(prob[np.array(sl[1:1+len(ix)])])>prob[anchor]),same_ordinary=q1==choices["ordinary"]))
            n+=36+24*len(val)
    assert n==json.loads((D/"native.json").read_bytes())["physical_episodes"]
    return rows,diag,n
def main():
    O.mkdir();rows,diag,n=read()
    for fname,data in [("world_rule.csv",rows),("world_proposals.csv",diag)]:
        with (O/fname).open("x",encoding="utf8",newline="") as s:
            w=csv.DictWriter(s,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    raw={(r["family"],r["world"],r["model"],r["rule"]):r for r in rows}; dg={(r["family"],r["world"],r["model"]):r for r in diag}
    groups={f:sorted({r["world"] for r in diag if r["family"]==f}) for f in F}
    boot={f:np.random.default_rng(np.random.SeedSequence([seed0,F.index(f)])).multinomial(len(ids),np.ones(len(ids))/len(ids),size=6000)/len(ids) for f,ids in groups.items()}
    rates={};pairs={};diagn={}
    for label,fs in {"original5":F[:5],**{f:[f] for f in F}}.items():
        rates[label]={};pairs[label]={};diagn[label]={}
        for name in A:
            vals={q:{f:np.array([[raw[f,w,name,q][k] for k in ("practice18","held24","paid42","expected_held")] for w in groups[f]]) for f in fs} for q in RULES}
            rates[label][name]={q:dict(zip(("practice18","held24","paid42","expected_held"),np.mean([v.mean(0) for v in d.values()],axis=0))) for q,d in vals.items()}
            pairs[label][name]={}
            for other in ("history","fresh_only","ordinary","anchor"):
                v=[vals["updated"][f]-vals[other][f] for f in fs];e=np.mean([x.mean(0) for x in v],axis=0);samples=np.mean([boot[f]@x for f,x in zip(fs,v)],axis=0)
                q=np.quantile(samples,[.025,.975],axis=0)
                pairs[label][name]["updated-"+other]={k:[m,lo,hi] for k,m,lo,hi in zip(("practice18","held24","paid42","expected_held"),e,q[0],q[1])}
            diagnostic={}
            for k in ("changes","better","worse","neutral_changed","same_ordinary","candidate_better_anchor"):
                vs=[[dg[f,w,name][k] for w in groups[f]] for f in fs]
                diagnostic[k]=dict(n=sum(map(sum,vs)),rate_equal_family=float(np.mean([np.mean(x) for x in vs])))
            ns=[dg[f,w,name]["suggestions"] for f in fs for w in groups[f]]
            diagnostic["proposals_by_count"]={str(k):ns.count(k) for k in (0,1,2)};diagn[label][name]=diagnostic
    put("rates.json",rates);put("paired.json",pairs);put("changes.json",diagn);put("audit.json",{"incident_worlds":sum(map(len,groups.values())),"native_episodes_accounted":n,"worlds_per_family":{k:len(v) for k,v in groups.items()},"weight_updates":0})
    print("checked actual held-out execution, choices and costs:",n,"episodes")
if __name__=="__main__":main()
