"""Read-only scoring of external traces. No candidate search, simulator, or training."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
from pathlib import Path
import csv,gzip,hashlib,importlib.util,json
import numpy as np

P=Path(__file__).resolve().parent;O=P/"run1";D=P/"analysis1"
C=json.loads((P/"contract.json").read_bytes());POL=C["policies"];F=C["worlds"];W=["uniform","repeat"]
spec=importlib.util.spec_from_file_location("read251",P.parent/"learning_opportunity_v251/readout.py")
rr=importlib.util.module_from_spec(spec);spec.loader.exec_module(rr)
NAMES=("old","relevant","balanced","cost","blind")
COMPARE=[("force_relevant","force_old"),("force_relevant","force_balanced"),("force_relevant","force_cost"),
         ("force_relevant","force_blind"),("force_relevant","ordinary"),
         ("route_relevant","route_old"),("route_relevant","route_balanced"),("route_relevant","route_cost"),
         ("route_relevant","route_blind"),("route_relevant","ordinary"),("route_relevant","old_static8"),
         ("direct_relevant","ordinary"),("direct_relevant","route_relevant"),("direct_relevant","old_static8"),
         ("route_old","ordinary"),("old_static8","ordinary")]

def store(p,d):
    with p.open("x",encoding="utf8") as f:json.dump(d,f,allow_nan=False,indent=2,ensure_ascii=False)
def savecsv(p,rows):
    with p.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def get(path):
    with gzip.open(path,"rt",encoding="utf8") as f:d=json.load(f)
    data=(O/"decisions"/(path.name[:-8]+".json")).read_bytes()
    assert d["decision_sha"]==hashlib.sha256(data).hexdigest();s=json.loads(data)
    fam,seed=s["family"],s["seed"];pair=s["pair"];f=s["focal"];past=s["past"];h=d["hidden"]
    assert d["seed"]==seed and d["family"]==fam and d["pair"]==pair
    assert s["weights"]=="2a05807ca5310faa8d86ff2a5bbcb69538627c16690f5af0fcd464d69b1cf24e"
    prob=rr.truth_terms(h,fam);x=np.array(past)
    assert np.array_equal(x[:16]//2,d["prefix"]) and np.all((x%2)==(np.asarray(d["history_u"])<prob[x//2]))
    cnt={}
    for z in past[:16]:
        if not z%2:cnt[z//2]=1+cnt.get(z//2,0)
    assert (max(cnt,key=cnt.get) if cnt else None)==f
    nh,sh=rr.encoding_hist(past[:16]);tied=0
    for ix in range(16,23):
        v=rr.means(nh,sh)[0];a=past[ix]//2;e=rr.greedy(v,range(16),d["history_tie"][ix][4])
        tied+=rr.close_policy(v[None],np.array([a]),np.array([e]));nh[a]+=1;sh[a]+=past[ix]%2
    mu=rr.means(nh,sh)[0];rows=[];proposals=[];refs=[];eps=23;rootsn=0;history=sum(x%2);paid7=sum(x[16:]%2)
    for mode in W:
        z=s["decision"][mode];ids=z["roots"];k=len(ids);R=len(d["reps"]);g=ids[0];assert R==8 and len(set(ids))==k
        assert set(z["policies"])==set(POL)
        if f is not None:
            aa=z["candidates"];bc=aa["cost"];bn=aa["relevant"];bo=aa["old"]
            assert g not in aa.values() and np.allclose(z["mu"],mu,rtol=0,atol=2e-13) and abs(mu[bn]-mu[bc])<1.1e-12
            assert z["policies"]["direct_relevant"]==(bn if round(z["merit"][bn],12)>round(z["merit"][g],12) else g)
            for a in NAMES:
                need=aa[a] if round(z["dynamic_gaps"][ids.index(aa[a])],12)>0 else g
                assert z["policies"]["force_"+a]==aa[a] and z["policies"]["route_"+a]==need
            pin=dict(mode=mode,family=fam,seed=seed,old=bo,new=bn,cost=bc,balanced=aa["balanced"],blind=aa["blind"],
                     same_old=int(bo==bn),same_cost=int(bc==bn),same_blind=int(aa["blind"]==bn),
                     equivalent_old=int(z["old_new_equivalent"]),equivalent_cost=int(z["cost_new_equivalent"]),
                     cost_class=z["cost_class"],mean_old=float(mu[bo]),mean_new=float(mu[bn]),mean_g=float(mu[g]),
                     old_merit=z["merit"][bo],new_merit=z["merit"][bn],cost_merit=z["merit"][bc],orbit_group_size=z["symmetries"])
            proposals.append(pin)
        else:assert ids==[g] and set(z["policies"].values())=={g}
        trace=np.asarray([v["work"][mode] for v in d["reps"]],dtype=np.uint8)
        assert trace.shape==(8,k,33) and (trace<32).all()
        eps+=R*k*33;rootsn+=R*k
        menus=[];uniforms=[];tie=[]
        for v in d["reps"]:
            base=v["base"];m=np.asarray(base["menus"])
            if mode=="repeat":m=np.where(np.array(v["repeat_flags"])[:,None],pair,m)
            menus.append(m);uniforms.append(base["u"]);tie.append(np.asarray(base["tie"])[1:,4])
        menus=np.asarray(menus);uniforms=np.asarray(uniforms);tie=np.asarray(tie);a=trace//2;y=trace%2
        assert np.all(a[:,:,0]==ids) and np.all((a[:,:,1:,None]==menus[:,None,:,:]).any(-1))
        assert np.all(y==(uniforms[:,None,:]<prob[a]))
        n=np.repeat(nh[None],R*k,axis=0);succ=np.repeat(sh[None],R*k,axis=0);ii=np.arange(R*k)
        n[ii,a[:,:,0].ravel()]+=1;succ[ii,a[:,:,0].ravel()]+=y[:,:,0].ravel()
        vm=rr.means(n,succ)
        md=np.zeros(R*k);hit=np.zeros(R*k);true=rr.delta(prob,f) if f is not None else None
        repair=f is not None and max(true)>1e-12
        if f is not None:
            for ix,vec in enumerate(vm):
                v=rr.delta(vec,f);md[ix]=np.mean(abs(v-true));order=np.lexsort((s["diag_tie"],-np.round(v,12)))
                top=[i for i in order if np.round(v[i],12)>0][:2];hit[ix]=any(true[i]>1e-12 for i in top)
        for t in range(32):
            m=np.repeat(menus[:,t],k,axis=0);u=np.repeat(tie[:,t],k,axis=0)
            exp=rr.pick2(vm,m,u);act=a[:,:,t+1].ravel()
            tied+=rr.close_policy(vm,act,exp);n[ii,act]+=1;succ[ii,act]+=y[:,:,t+1].ravel()
            if t<31:vm=rr.means(n,succ)
        ys=y.sum(axis=2);ps=prob[a].sum(axis=2)
        ng=ids.index(g);p0=prob[a[:,ng,1:]]
        for pl,act in z["policies"].items():
            j=ids.index(act);fut=a[:,j,1:];pv=prob[fut]
            rows.append(dict(mode=mode,family=fam,seed=seed,policy=pl,root_id=act,probe=int(act!=g),
                root=float(y[:,j,0].mean()),deploy=float(y[:,j,1:].sum(1).mean()),paid=float(ys[:,j].mean()),
                whole40=float(paid7+ys[:,j].mean()),whole56=float(history+ys[:,j].mean()),
                paid_probability=float(ps[:,j].mean()),mae=float(md.reshape(R,k)[:,j].mean()) if f is not None else None,
                hit=float(hit.reshape(R,k)[:,j].mean()) if repair else None,
                changed=float((fut!=a[:,ng,1:]).mean()),consequential=float((pv!=p0).mean()),
                better=float((pv>p0).mean()),worse=float((pv<p0).mean()),
                repeat_deploy_y=int((y[:,j,1:]*(menus==pair).all(2)).sum()),repeat_deploy_n=int((menus==pair).all(2).sum()),
                eligible=int(f is not None),repairable=int(repair)))
            if d["legacy"]:
                refs.append(dict(mode=mode,family=fam,seed=seed,policy=pl,paid=int(ys[0,j]),whole40=int(paid7+ys[0,j])))
        if d["legacy"]:
            for pl,item in d["legacy"][mode].items():
                seq=np.asarray(item["actual"]);act=seq//2;sy=seq%2
                assert np.array_equal(seq[:16],past[:16]) and np.all(sy==(np.r_[d["history_u"],uniforms[0]]<prob[act]))
                assert np.all((act[24:,None]==menus[0]).any(1));eps+=56
                refs.append(dict(mode=mode,family=fam,seed=seed,policy=pl,paid=int(sy[23:].sum()),whole40=int(sy[16:].sum())))
    return rows,proposals,refs,eps,rootsn,tied

def mean(rows,keys):
    return {k:float(np.mean([r[k] for r in rows if r.get(k) is not None])) for k in keys if any(r.get(k) is not None for r in rows)}
def summary(rows,prop,refs):
    ss={};pr={};lg={};ci={};rng=np.random.default_rng(2529307)
    byf={f:sorted(set(r["seed"] for r in rows if r["family"]==f)) for f in F}
    B={f:rng.multinomial(len(v),np.ones(len(v))/len(v),size=6000).astype(float) for f,v in byf.items()}
    tab={(r["mode"],r["seed"],r["policy"]):r for r in rows}
    for mode in W:
        ss[mode]={};pr[mode]={};lg[mode]={};ci[mode]={}
        for label in ["all"]+F:
            ff=F if label=="all" else [label];plrows=[r for r in rows if r["mode"]==mode and r["family"] in ff]
            ps=[r for r in prop if r["mode"]==mode and r["family"] in ff];cs=[r for r in refs if r["mode"]==mode and r["family"] in ff]
            ss[mode][label]={p:mean([r for r in plrows if r["policy"]==p],
                ["paid","root","deploy","whole40","whole56","probe","mae","hit","changed","consequential","better","worse","paid_probability"]) for p in POL}
            pr[mode][label]=dict(eligible=len(ps),worlds=len(plrows)//len(POL),repairable=sum(r["repairable"] for r in plrows if r["policy"]=="ordinary"),
                **mean(ps,["same_old","same_cost","same_blind","equivalent_old","equivalent_cost","cost_class","mean_old","mean_new","mean_g"]))
            lg[mode][label]={p:mean([r for r in cs if r["policy"]==p],["paid","whole40"]) for p in POL+["v235_age","short4","v249"]}
            out={}
            keys=["paid","root","deploy","paid_probability","hit","mae"]
            for p,q in COMPARE:
                arrays=[];num=np.zeros((6000,len(keys)));den=np.zeros_like(num)
                for f in ff:
                    t=[(tab[mode,i,p],tab[mode,i,q]) for i in byf[f]]
                    vals=np.asarray([[a[k]-b[k] if a[k] is not None else np.nan for k in keys] for a,b in t])
                    good=np.isfinite(vals);num+=B[f]@np.nan_to_num(vals);den+=B[f]@good.astype(float);arrays.append(vals)
                z=np.concatenate(arrays);u={}
                for j,key in enumerate(keys):
                    v=z[:,j];v=v[np.isfinite(v)]
                    if not len(v):u[key]=None;continue
                    x=num[den[:,j]>0,j]/den[den[:,j]>0,j]
                    u[key]=dict(diff=float(v.mean()),lo=float(np.quantile(x,.025)),hi=float(np.quantile(x,.975)),
                                n=len(v),win=int((v>1e-12).sum()),tie=int((abs(v)<=1e-12).sum()),loss=int((v< -1e-12).sum()))
                out[p+"-"+q]=u
            ci[mode][label]=out
    return ss,pr,lg,ci
def main():
    D.mkdir();rows=[];props=[];refs=[];e=roots=tied=0
    for p in sorted((O/"data").glob("*.json.gz")):
        r,ps,ref,ep,rt,t=get(p);rows+=r;props+=ps;refs+=ref;e+=ep;roots+=rt;tied+=t
    actual=json.loads((O/"native.json").read_bytes())
    assert e==actual["actual_episodes"] and roots==actual["actual_distinct_root_executions"] and len(props)==2*actual["eligible"]
    s,p,l,c=summary(rows,props,refs)
    store(D/"summary.json",s);store(D/"proposal_changes.json",p);store(D/"paired.json",c);store(D/"legacy.json",l)
    savecsv(D/"world_policy.csv",rows);savecsv(D/"world_proposals.csv",props);savecsv(D/"legacy_replica0.csv",refs)
    a=dict(worlds=actual["worlds"],condition_specific_worlds=2*actual["worlds"],physical_episodes_checked=e,
           steps_equivalent_four_action_traces=e*4,root_executions=roots,rounding_only_disagreements=tied,
           note="All six hypothetical/real roles separate: proposals and routes prewritten; stored only physically used outcomes. Up to six root actions, not six independent worlds.")
    store(D/"audit.json",a);print(json.dumps(a),flush=True)
if __name__=="__main__":main()
