import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[var]="1"
import gzip,hashlib,json,sys,time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from mechanism import FeedbackLearner,Language,FULL,PLAN,EXEC
from relay import Relay,rule,schedule
from study import snap
from evidence import Inquiry
C=json.loads((P/"contract.json").read_bytes());D=P/"run1";lang=None
def write(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def system(seed):
    pub,plant=[np.random.default_rng(z) for z in np.random.SeedSequence([2559381,seed]).spawn(2)]
    perm=list(map(int,pub.permutation(16)));x=perm[0];zero=np.zeros(16,dtype=int);dr=rule(plant,x);dr2=rule(plant,x)
    val=int(plant.choice([v for v in range(1,5) if v!=dr[x]]))
    dr2=np.where(dr2!=0,val,0);s=int(plant.integers(2));t=int(plant.integers(2))
    return perm,([dr,zero] if s==0 else [zero,dr]),([dr2,zero] if t==0 else [zero,dr2])
def stream(mode,course,seed,sup,original,repl):
    l=lang;a=FeedbackLearner(l,sup);env=Relay(*original);states=[];events=[];incs=[];calls=[];readct=0
    later=original[::-1] if course=="relocated" else repl if course=="replaced" else original
    def job(x,g,s,prog):
        f=env.deliver(x,g,s,l.commands(prog,x));a.observe(f);events.append(f.row());return f
    for t,x in enumerate(sup[1:5]):job(x,(seed+t)%5,FULL,a.prog)
    anchor=sup[0]
    live=[(FULL,anchor),(FULL,anchor),(PLAN,anchor),(EXEC,anchor),(FULL,sup[5]),(PLAN,sup[6]),(EXEC,sup[7]),(FULL,anchor)]
    for t,(sc,x) in enumerate(live):
        if t==1:env.p,env.e=[s.copy() for s in later]
        if course=="one_off" and t==2:env.p[x]=(int(env.p[x])+1)%5
        f=job(x,(seed+2*t+1)%5,sc,a.prog);calls.append(f.event)
        if course=="one_off" and t==2:env.p[x]=later[0][x]
        if f.failed and len(incs)<3:
            u=schedule(seed,t);at_start=len(events);qs=[];auditids=[]
            if not incs:
                for j in range(6):
                    kind,key,dis=a.select_evidence("active",sup[int(u["job"][j])],u["ut"][j])
                    if kind=="read":
                        v=env.read(key);a.note_audit(key,v);readct+=1;qs.append(dict(kind=kind,ref=key,at=len(events),out=v))
                    else:
                        h=job(key,int(u["goal"][j]),FULL,a.prog);qs.append(dict(kind=kind,ref=h.event,at=h.event,out=h.out))
                cand,fit=a.nominate(u["nom"]);origin="common";prior_ct=None
            else:
                q=Inquiry(a,mode);prior_ct=len(q.old);hist=q.old.copy()
                ab=np.random.default_rng(np.random.SeedSequence([25593,seed,t])).integers(36,size=6)
                for j in range(6):
                    xx,ss,div,mx=q.ask(u["ut"][j],ab[j]);pre=q.sources();nb=len(q.ids)
                    h=job(xx,int(u["goal"][j]),ss,a.prog);re=q.learn_from(h)
                    before=len(hist);hist=hist[l.values(xx,ss,hist)==h.residual()]
                    qs.append(dict(kind="now",ref=h.event,at=h.event,out=h.out,x=xx,scope=ss,score=div,max_score=mx,before=pre,after=q.sources(),n_before=nb,n_after=len(q.ids),old_before=before,old_after=len(hist),reopen=re))
                cand,origin=q.nominate(u["nom"]);fit=dict(remaining=len(q.ids),reopens=q.reopens)
            old=a.prog;panel=[x]+[sup[int(j)] for j in u["panel"] if sup[int(j)]!=x][:2];pairs=[]
            for k,xx in enumerate(panel):
                for s in (FULL,PLAN,EXEC):
                    gg=int(u["targets"][k,s]);pairs.append((job(xx,gg,s,old),job(xx,gg,s,cand)))
            decision=a.write_from_trial(cand,pairs)
            incs.append(dict(t=t,trigger=f.event,start=at_start,queries=qs,historical_initial_count=prior_ct,origin=origin,fit=fit,panel=panel,pairs=[(a.event,b.event) for a,b in pairs],decision=decision))
        if t==0:states.append(snap(l,a.prog,env.p,env.e,seed))
    states.append(snap(l,a.prog,env.p,env.e,seed))
    return dict(events=events,live=calls,inquiries=incs,first=states[0],last=states[1],reads=readct,jobs=env.events,stages=env.ticks)
def case(k):
    global lang
    if lang is None:lang=Language()
    seed=C["seed_start"]+k;perm,orig,repl=system(seed);total=np.zeros(6,dtype=int)
    data=dict(seed=seed,support=perm[:12],holdout=perm[12:],original=[v.tolist() for v in orig],replacement=[v.tolist() for v in repl],courses={})
    for course in C["courses"]:
        data["courses"][course]={}
        for mode in C["arms"]:
            o=stream(mode,course,seed,perm[:12],orig,repl);data["courses"][course][mode]=o
            total+=np.array([o["jobs"],o["stages"],o["reads"],len(o["inquiries"]),o["first"]["jobs"]+o["last"]["jobs"],o["first"]["ticks"]+o["last"]["ticks"]])
    with gzip.open(D/"data"/f"{seed}.json.gz","xt",encoding="utf8",compresslevel=3) as out:json.dump(data,out,separators=(",",":"),allow_nan=False)
    return total
def main():
    D.mkdir();(D/"data").mkdir()
    sources=[P/f for f in ("MODEL.md","contract.json","evidence.py","run_followup.py")]+[P.parent/f for f in ("mechanism.py","relay.py","study.py")]+[P.parent.parent/"factor_trial_v250"/f for f in ("program.py","run1/model.pt")]
    pins={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    write(D/"start.json",dict(time=datetime.now(timezone.utc).isoformat(),inputs=pins))
    st=time.perf_counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:tot=sum(pool.map(case,range(C["n"]),chunksize=2))
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in pins.items())
    meta=dict(zip(("operating_jobs","operating_stages","receipt_reads","inquiries","eval_jobs","eval_stages"),map(int,tot)))
    meta.update(base_seeds=C["n"],worlds=C["n"]*4,streams=C["n"]*16,trial_jobs=meta["inquiries"]*18,optimizer_steps=0,elapsed_seconds=time.perf_counter()-st)
    write(D/"native.json",meta);print(json.dumps(meta))
if __name__=="__main__":main()
