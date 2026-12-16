"""Offline independent outcome accounting and exact fit from public actions and actual terminals."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import csv,gzip,itertools,json,math,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent; D=P/"run1"; C=json.loads((P/"contract.json").read_bytes()); O=P/"analysis1"
F,A,S=C["families"],C["arms"],C["schedules"]
I,J=np.triu_indices(16,1);ALL=np.arange(16)
MS=[1,2,4,8]+[2**i+2**j for i,j in itertools.combinations(range(4),2)]
LF=np.array([math.lgamma(n+1) for n in range(100)])
def groups(name):
    bits=(ALL[:,None]>>np.arange(4))%2
    cols=[np.zeros(16,dtype=int)]+[bits[:,i] for i in range(4)]
    for i,j in itertools.combinations(range(4),2):
        cell=2*bits[:,i]+bits[:,j]
        if name=="old":cols += [(cell==k).astype(int) for k in range(4)]
        elif name=="independent_cells":cols.append(cell)
        else:
            for z in itertools.product(range(4),repeat=4):
                normal=tuple(dict.fromkeys(z))
                if normal!=tuple(range(len(normal))):continue
                if (z[0]==z[1] and z[2]==z[3]) or (z[0]==z[2] and z[1]==z[3]):continue
                cols.append(np.array(z)[cell])
    gg=np.stack(cols,axis=1);h=np.arange(len(cols));return gg,h,np.log([1/3]+[1/12]*4+[1/(3*(len(cols)-5))]*(len(cols)-5))
NETWORK={n:groups(n) for n in A}
def batchpost(codes,name):
    g,h,lp=NETWORK[name]; ix=g+(4*h)
    n=np.bincount(ix[codes>>1].ravel(),minlength=4*len(h)).reshape(-1,4)
    ss=np.bincount(ix[codes[codes%2==1]>>1].ravel(),minlength=4*len(h)).reshape(-1,4)
    l=lp+(LF[ss]+LF[n-ss]-LF[n+1]).sum(1)
    w=np.exp(l-l.max());w/=w.sum()
    return w,((1+ss[h,g])/(2+n[h,g]))@w
def ds(p,f):
    return np.array([p[f^mask]-max(p[f^m] for m in range(mask) if (m&mask)==m) for mask in MS])
def expected_regret(mu,truth):
    x=np.round(mu[I],12);y=np.round(mu[J],12)
    chosen=np.where(x>y,truth[I],np.where(x<y,truth[J],(truth[I]+truth[J])/2))
    return (np.maximum(truth[I],truth[J])-chosen).mean()
def get_truth(f,t):
    if f=="random_four_cell":
        i,j=t["positions"];return np.array(t["rates"])[2*((ALL>>i)%2)+((ALL>>j)%2)]
    v=np.array([((ALL>>i)%2==z) for i,z in zip(t["positions"],t["harmful_levels"])])
    risk={"single":v[0],"either":v.any(0),"joint":v.all(0),"parity":v.sum(0)%2==1,"three_way_parity":v.sum(0)%2==1}
    if f=="null_noise":return np.full(16,(t["p_good"]+t["p_bad"])/2)
    return np.where(risk[f],t["p_bad"],t["p_good"])
def put(name,obj):
    with (O/name).open("x",encoding="utf-8") as z:json.dump(obj,z,ensure_ascii=False,allow_nan=False,indent=2)
def valid(v):return None if not np.isfinite(v) else float(v)
def rate(row):return float(np.mean(row))
K=["paid40","paid72","practice8","early32","late32","regret24","regret56","contrast_mae24","share_equal24","share_unequal24"]
def main():
    O.mkdir(); rows=[];phys=clusters=same=snapchecks=0;t0=time.perf_counter()
    for path in sorted((D/"data").glob("*.gz")):
        with gzip.open(path,"rt",encoding="utf8") as z:d=json.load(z)
        f=d["family"];seed=d["seed"];truth=get_truth(f,d["truth"]); np.testing.assert_array_equal(truth,d["truth"]["probabilities"])
        focal=d["focal"];inc=focal is not None
        pre=np.array(d["common"]);assert np.array_equal(pre%2,np.array(d["prefix_u"])<truth[pre>>1])
        assert inc==bool(np.any(pre%2==0));phys+=16;clusters+=inc
        if inc:
            cnt={}
            for code in pre:
                if not code%2:cnt[code>>1]=cnt.get(code>>1,0)+1
            assert focal==max(cnt,key=cnt.get)
        pairsame=truth[I]==truth[J]; byarm={(s,a):[] for s in S for a in A}
        for rep in d["reps"]:
            inp=rep["inputs"];u=np.array(inp["u"]);menus=np.array(inp["menus"])
            for s in S:
                prev=None
                for name in A:
                    arm=rep["arms"][s][name];code=np.array(arm["raw"]);act=code>>1;y=code%2
                    assert np.all(y==(u<truth[act])) and np.all(np.any(act[8:,None]==menus,axis=1))
                    if s=="balanced" and inc:
                        np.testing.assert_array_equal(act[:8],d["balanced"])
                        if prev is not None:np.testing.assert_array_equal(code[:8],prev)
                        prev=code[:8]
                    snaps=[]
                    for cut in (8,40):
                        w,mu=batchpost(np.r_[pre,code[:cut]],name);v=arm["snap"][str(cut+16)]
                        if cut==8:
                            np.testing.assert_allclose(w,v["w"],rtol=0,atol=2e-13);w24=w
                        np.testing.assert_allclose(mu,v["mu"],rtol=0,atol=2e-13);snaps.append(mu);snapchecks+=1
                    m,m2=snaps;g=NETWORK[name][0];pool=(g[I]==g[J])@w24
                    x=[rate(y[:40]),rate(y),rate(y[:8]),rate(y[8:40]),rate(y[40:]),expected_regret(m,truth),expected_regret(m2,truth),
                       np.abs(ds(m,focal)-ds(truth,focal)).mean() if inc else np.nan,
                       pool[pairsame].mean() if pairsame.any() else np.nan,pool[~pairsame].mean() if (~pairsame).any() else np.nan]
                    byarm[s,name].append(x);phys+=len(code)
                if s=="balanced" and inc:same+=1
        for (s,a),xx in byarm.items():
            v=np.array(xx); yy=[valid(v[:,j].mean()) for j in range(len(K))]
            rows.append(dict(family=f,world=seed,incident=inc,schedule=s,model=a,**dict(zip(K,yy))))
    native=json.loads((D/"native.json").read_bytes())
    assert phys==native["actual_task_episodes"] and clusters==native["prefix_incidents"] and len(rows)==len(F)*C["n"]*len(S)*len(A)
    with (O/"world.csv").open("x",encoding="utf8",newline="") as z:
        t=csv.DictWriter(z,fieldnames=list(rows[0]));t.writeheader();t.writerows(rows)
    dic={(r["family"],r["world"],r["schedule"],r["model"]):r for r in rows}
    comparisons=[(s,a,s,b) for s in S for a,b in [(A[2],A[0]),(A[2],A[1]),(A[1],A[0])]]+[(S[1],a,S[0],a) for a in A]
    sections={"original5":F[:5],**{f:[f] for f in F}}
    means={};pairs={};counts={}
    for section,fs in sections.items():
        means[section]={};pairs[section]={};rg=np.random.default_rng(253192)
        seeds={f:sorted({r["world"] for r in rows if r["family"]==f}) for f in fs}
        counts[section]={"worlds":sum(map(len,seeds.values())),"incident":sum(dic[f,w,S[0],A[0]]["incident"] for f in fs for w in seeds[f])}
        allvals={}
        for s in S:
            means[section][s]={}
            for a in A:
                vals={f:np.array([[np.nan if dic[f,w,s,a][k] is None else dic[f,w,s,a][k] for k in K] for w in seeds[f]]) for f in fs}
                allvals[s,a]=vals
                avg=[[q[~np.isnan(q)].mean() if np.isfinite(q).any() else np.nan for q in v.T] for v in vals.values()]
                means[section][s][a]={k:valid(np.mean(col[np.isfinite(col)])) if np.isfinite(col).any() else None for k,col in zip(K,np.array(avg).T)}
        # Reuse same world-level bootstrap weights across arms. Metrics for matched-history
        # diagnostics below use only incident worlds, never uneven arms within a world.
        for s1,a1,s0,a0 in comparisons:
            key=f"{s1}:{a1} - {s0}:{a0}"
            intervals={}
            for k in ("paid40","paid72","practice8","early32","late32","regret24","contrast_mae24"):
                j=K.index(k);each=[];boots=[]
                for f in fs:
                    v=(allvals[s1,a1][f]-allvals[s0,a0][f])[:,j]
                    if k in ("regret24","contrast_mae24"):v=v[np.array([bool(dic[f,w,s1,a1]["incident"]) for w in seeds[f]])]
                    if not len(v):continue
                    each.append(float(v.mean()))
                    # deterministic, paired world resampling with independent strata
                    rseed=np.random.SeedSequence([253192,F.index(f),len(v)]);rr=np.random.default_rng(rseed)
                    if (F.index(f),len(v)) not in bootcache:
                        bootcache[F.index(f),len(v)]=rr.multinomial(len(v),np.full(len(v),1/len(v)),size=6000).astype(float)/len(v)
                    boots.append(bootcache[F.index(f),len(v)]@v)
                v=np.mean(boots,axis=0);lo,hi=np.quantile(v,[.025,.975]);intervals[k]=[float(np.mean(each)),float(lo),float(hi)]
            pairs[section][key]=intervals
    put("rates.json",means);put("paired.json",pairs);put("audit.json",dict(checked_real_episodes=phys,actual_steps=4*phys,worlds=native["worlds"],incident=clusters,balanced_identical_histories=same,checked_posteriors_from_scratch=snapchecks,cohorts=counts,seconds=time.perf_counter()-t0))
    print("checked",phys,"four-action episodes;",same,"identical balanced histories;",snapchecks,"independent posterior readouts",flush=True)
bootcache={}
if __name__=="__main__":main()
