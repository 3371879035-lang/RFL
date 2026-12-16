import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import csv,json,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from audit_math import audit,truth
P=Path(__file__).resolve().parent;C=json.loads((P/"contract.json").read_bytes());F=C["families"];POL=C["policies"];S=C["streams"];D=P/"run1";O=P/"analysis2"
def put(name,v):
    with (O/name).open("x",encoding="utf8") as z:json.dump(v,z,allow_nan=False,ensure_ascii=False,indent=2)
def choose(scores,ut,opts):
    sc=np.where(opts>=0,np.round(scores,12),-np.inf)
    best=(sc==sc.max(-1,keepdims=True))&(opts>=0)
    k=(ut*best.sum(-1)).astype(int);ix=np.argmax(best&(np.cumsum(best,axis=-1)==k[...,None]+1),axis=-1)
    return np.take_along_axis(opts,ix[...,None],axis=-1)[...,0]
def heads(x):
    t,d,j,l,g,b=np.moveaxis(x,-1,0)[:6]
    return np.stack((j,t,d,(t+d)/2,d+l*(t-d),d+g*(t-d),d+b*(j-d)),axis=-1)
def one(path):
    with np.load(path,allow_pickle=False) as z:q={k:z[k] for k in z.files}
    seed=int(q["world"]);fam=F[int(q["fi"])];p=truth(fam,json.loads(str(q["truth_json"])));assert np.array_equal(p,q["prob"])
    common=q["common"];act=common>>1
    assert np.array_equal(common%2,q["prefix_u"]<p[act]) and np.array_equal(act[:16],q["first16"])
    counts={}
    for v in common[:16]:
        if v%2==0:counts[int(v>>1)]=counts.get(int(v>>1),0)+1
    focal=max(counts,key=counts.get) if counts else -1;assert focal==int(q["focal"])
    if focal>=0:assert np.array_equal(act[16:],q["balanced"])
    c=q["codes"];on=c[:,:,:,0]!=255;i,r,j=np.nonzero(on);cc=c[on];a=cc>>1;y=(cc%2).astype(float)
    assert np.all(cc!=255) and not np.any((c!=255)&~on[...,None])
    assert np.all(on[1,:,:7]) and not np.any(on[1,:,7]) and np.all(on[0]==(focal>=0))
    menus=q["menus"][i,r];u=q["noise"][i,r];ut=q["tie"][i,r];fs=q["quote"][on];po=q["after"][on]
    valid=menus>=0;assert np.array_equal(np.isfinite(fs[...,0]),valid)
    if focal>=0:
        assert all(np.array_equal(np.unique(q["menus"][0,rr][q["menus"][0,rr]>=0]),np.unique(q["tickets"])) for rr in range(C["replicas"]))
    assert np.all(np.any(menus==a[:,:,None],axis=-1)) and np.array_equal(y,u<p[a])
    h=heads(fs);which=np.where(j==7,4,j)
    pred=h[np.arange(len(j)),:,:,which];assert np.max(abs(pred[valid]-fs[...,6][valid]))<2e-14
    want=choose(fs[...,6],ut,menus)
    for ii in np.flatnonzero(j==7):want[ii,:18]=q["bals"][i[ii],r[ii],:18]
    assert np.array_equal(want,a)
    idx=np.argmax(menus==a[:,:,None],axis=-1)
    sel=fs[np.arange(len(a))[:,None],np.arange(42)[None,:],idx]
    err=audit(common,q["warm"],menus,cc,fs,po,a,sel,valid)
    # Exact distinct calls: one actual simulator fork per time/plan; not independent seed N.
    aa=np.sort(np.where(c!=255,c>>1,99),axis=2)
    ne=24+int(((aa[:,:,0,:]<99)).sum())+int(((aa[:,:,1:,:]<99)&(aa[:,:,1:,:]!=aa[:,:,:-1,:])).sum())
    assert ne==int(q["physical"]) and int(q["charged_branch"])==cc.size
    best=np.where(valid,p[np.maximum(menus,0)],-np.inf).max(-1)
    loss=best-p[a];wrong=loss>1e-14;hit=~wrong
    run=hit[:,:16]&hit[:,1:17]&hit[:,2:18]
    cens=~run.any(1);t3=np.where(cens,19,3+np.argmax(run,axis=1))
    rs={f"rate{k}":y[:,:k].mean(1) for k in C["checkpoints"]}
    rs.update(fails18=18-y[:,:18].sum(1),fails42=42-y.sum(1),rate_late24=y[:,18:].mean(1),full42=(int((common%2).sum())+y[:,:18].sum(1))/42,
              full66=(int((common%2).sum())+y.sum(1))/66,wrong18=wrong[:,:18].sum(1),regret18=loss[:,:18].sum(1),t3cap18=t3,censor18=cens,
              mean_local=sel[...,3].mean(1),mean_shared=sel[...,4].mean(1),mean_link=sel[...,5].mean(1),
              transfer_up=(po[...,0]-sel[...,3]>1e-12).sum(1),transfer_down=(po[...,0]-sel[...,3]<-1e-12).sum(1))
    rows=[];diag=[]
    for ii,reg in enumerate(S):
        for jj,name in enumerate(POL):
            m=(i==ii)&(j==jj)
            if not np.any(m):continue
            rows.append(dict(world=seed,family=fam,incident=focal>=0,stream=reg,model=name,**{k:float(v[m].mean()) for k,v in rs.items()}))
        # Every expert evaluated prospectively on exactly the V253 ordinary actions and feedback.
        m=(i==ii)&(j==0)
        if not np.any(m):continue
        ff=h[m];xx=sel[m];hh=heads(xx);yy=y[m];ordact=a[m];vv=menus[m]
        raw=xx[...,0]-xx[...,1]
        spread=abs(raw)
        for jj,name in enumerate(POL[:7]):
            mu=hh[...,jj];picks=choose(ff[...,jj],ut[m],vv)
            logloss=-np.log(np.where(yy>0,mu,1-mu))
            vals=dict(logloss18=float(logloss[:,:18].mean()),logloss42=float(logloss.mean()),
                      brier42=float(((yy-mu)**2).mean()),change_from_joint=float((picks!=ordact).mean()),
                      changed_true_gain=float((p[picks]-p[ordact]).mean()),disagreement=float(spread.mean()))
            if jj==4:
                weights=xx[...,3];after=po[m,...,0];v=after-weights
                # This can go up on failures as well as successes.
                vals.update(local_weight=float(weights.mean()),local_weight_early=float(weights[:,:6].mean()),local_weight_late=float(weights[:,-6:].mean()),
                            up_on_failure=float(((v>1e-12)&(yy==0)).mean()),down_on_success=float(((v< -1e-12)&(yy==1)).mean()))
            diag.append(dict(world=seed,family=fam,stream=reg,model=name,**vals))
    return rows,diag,ne,cc.size,int(valid.sum()),err
PAIRS=[("score_local",k) for k in ("ordinary","fixed_half","direct","transfer")]+[("score_shared","ordinary"),("score_shared","score_local"),("link","ordinary"),("link","score_local"),("fixed_half","ordinary"),("direct","ordinary"),("roundrobin_local","score_local"),("roundrobin_local","ordinary")]
def means_pairs(data,metrics,for_diagnostics=False):
    vals={(r["stream"],r["family"],r["model"],r["world"]):r for r in data}
    means={};pairs={};sizes={};bs={}
    for stream in S:
        means[stream]={};pairs[stream]={};sizes[stream]={}
        mat={};worlds={f:sorted({r["world"] for r in data if r["family"]==f and r["stream"]==stream}) for f in F}
        for f,ws in worlds.items():
            n=len(ws);rr=np.random.default_rng(np.random.SeedSequence([254103,F.index(f),n]))
            bs[f]=rr.multinomial(n,np.full(n,1/n),size=6000).astype(float)/n
            for a in POL:
                if (stream,f,a,ws[0]) in vals:
                    mat[f,a]=np.array([[vals[stream,f,a,w][k] for k in metrics] for w in ws])
        for name,fs in {"original5":F[:5],**{f:[f] for f in F}}.items():
            sizes[stream][name]=sum(len(worlds[f]) for f in fs)
            means[stream][name]={a:dict(zip(metrics,np.mean([mat[f,a].mean(0) for f in fs],axis=0))) for a in POL if (fs[0],a) in mat}
            pairs[stream][name]={}
            for a,b in PAIRS:
                if (fs[0],a) not in mat or (fs[0],b) not in mat:continue
                vs=[mat[f,a]-mat[f,b] for f in fs]
                m=np.mean([v.mean(0) for v in vs],axis=0);q=np.quantile(np.mean([bs[f]@v for f,v in zip(fs,vs)],axis=0),[.025,.975],axis=0)
                pairs[stream][name][a+"-"+b]={k:[v,l,h] for k,v,l,h in zip(metrics,m,*q)}
    return means,pairs,sizes
def main():
    O.mkdir();allrows=[];diags=[];n=charged=nquotes=0;err=0.;t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for rows,dg,nn,ll,qq,ee in pool.map(one,sorted((D/"data").glob("*.npz")),chunksize=4):
            allrows.extend(rows);diags.extend(dg);n+=nn;charged+=ll;nquotes+=qq;err=max(ee,err)
    native=json.loads((D/"native.json").read_bytes());assert n==native["actual_distinct_four_step_episodes"] and charged==native["branches_charged_excluding_prefix"]
    for name,data in [("world_task.csv",allrows),("world_forecast_same_path.csv",diags)]:
        ks=list(dict.fromkeys(k for r in data for k in r))
        with (O/name).open("x",encoding="utf8",newline="") as f:w=csv.DictWriter(f,fieldnames=ks);w.writeheader();w.writerows(data)
    m,p,sizes=means_pairs(allrows,[k for k in allrows[0] if k not in ("world","family","stream","model","incident")])
    put("rates.json",m);put("paired.json",p)
    m,p,_=means_pairs(diags,["logloss18","logloss42","brier42","change_from_joint","changed_true_gain","disagreement"])
    put("forecast_same_path.json",m);put("forecast_paired.json",p)
    result=dict(physical=n,charged=charged,all_before_action_feasible_quotes_checked=nquotes,max_abs_independent_probability_or_trust_error=err,cohorts=sizes,seconds=time.perf_counter()-t)
    put("audit.json",result);print(json.dumps(result),flush=True)
if __name__=="__main__":main()
