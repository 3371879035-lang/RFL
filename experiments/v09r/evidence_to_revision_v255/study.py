import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import gzip,hashlib,json,time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch
from mechanism import HERE,V250,Language,FeedbackLearner,FULL,PLAN,EXEC
from relay import Relay,setup,schedule
C=json.loads((HERE/"contract.json").read_bytes());F=list(C["groups"]);ARMS=C["policies"];O=HERE/"run1";LANG=None
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,d):
    with p.open("x",encoding="utf8") as z:json.dump(d,z,indent=2,ensure_ascii=False,allow_nan=False)
def snap(lang,prog,p,e,seed):
    env=Relay(p,e);v=[]
    for x in range(16):
        row=[]
        for s in (FULL,PLAN,EXEC):
            goal=(seed+3*x+s)%5
            f=env.deliver(x,goal,s,lang.commands(prog,x));row.append(f.out)
        v.append(row)
    return dict(prog=prog,out=v,jobs=env.events,ticks=env.ticks)
def run_policy(l,name,fam,seed,support,p,e,swap):
    env=Relay(p,e);agent=FeedbackLearner(l,support);events=[];incs=[];calls=[]
    def job(x,g,s,prog):
        f=env.deliver(int(x),int(g),s,l.commands(prog,int(x)));agent.observe(f);events.append(f.row());return f
    for t,x in enumerate(support[1:5]):job(x,(seed+t)%5,FULL,agent.prog)
    a=support[0];program0=agent.prog;inspection=[];before_trials_switch=False;snaps=[]
    live=[(FULL,a),(FULL,a),(PLAN,a),(EXEC,a),(FULL,support[5]),(PLAN,support[6]),(EXEC,support[7]),(FULL,a)]
    for t,(scope,x) in enumerate(live):
        if t==1 and swap:env.p,env.e=env.e,env.p
        f=job(x,(seed+2*t+1)%5,scope,agent.prog);calls.append(f.event)
        if f.failed and len(incs)<3:
            u=schedule(seed,t);query=[]
            for j in range(6):
                kind,key,dis=agent.select_evidence(name,support[int(u["job"][j])],u["ut"][j])
                if kind=="read":
                    mid=env.read(key);agent.note_audit(key,mid)
                    query.append(dict(kind=kind,ref=key,value=mid,dis=dis,at=len(events)))
                else:
                    g=job(key,int(u["goal"][j]),FULL,agent.prog)
                    query.append(dict(kind=kind,ref=g.event,value=g.out,dis=dis,at=len(events)-1))
            candidate,notes=agent.nominate(u["nom"]);npast=len(events);old=agent.prog
            # Explicit experimental perturbation, never an input to the learner. Both
            # branches of every upcoming trial now see the same recovered service.
            if fam=="transient" and not before_trials_switch:
                env.p=np.zeros(16,dtype=int);env.e=np.zeros(16,dtype=int);before_trials_switch=True
            panel=[x]+[support[int(j)] for j in u["panel"] if support[int(j)]!=x][:2];pairs=[]
            for n,xx in enumerate(panel):
                for s in (FULL,PLAN,EXEC):
                    goal=int(u["targets"][n,s])
                    pairs.append((job(xx,goal,s,old),job(xx,goal,s,candidate)))
            result=agent.write_from_trial(candidate,pairs,blind=name=="ignore_trial")
            incs.append(dict(trigger=f.event,live=t,query=query,nomination_after=npast,fit=notes,
                              pairs=[(o.event,h.event) for o,h in pairs],panel=panel,decision=result))
        if t==0:snaps.append(snap(l,agent.prog,env.p,env.e,seed))
    snaps.append(snap(l,agent.prog,env.p,env.e,seed))
    return dict(events=events,inquiries=incs,live=calls,first=snaps[0],last=snaps[1],real_operating_jobs=env.events,operating_ticks=env.ticks,
                reads=sum(q["kind"]=="read" for h in incs for q in h["query"]),eval_jobs=sum(z["jobs"] for z in snaps),eval_ticks=sum(z["ticks"] for z in snaps))
def run_case(ik):
    global LANG
    torch.set_num_threads(1)
    if LANG is None:LANG=Language()
    i,k=ik;fam,seed,sup,hold,sides=setup(i,k);swap=fam=="twins" and k%2==0
    case=dict(family=fam,seed=seed,k=k,support=sup,holdout=hold,swapped_later=swap,sides=[],cross=[])
    jobs=ticks=evaljobs=evalticks=reads=ninc=0
    for p,e in sides:
        rows={}
        for name in ARMS:
            d=run_policy(LANG,name,fam,seed,sup,p,e,swap);rows[name]=d
            jobs+=d["real_operating_jobs"];ticks+=d["operating_ticks"];evaljobs+=d["eval_jobs"];evalticks+=d["eval_ticks"]
            reads+=d["reads"];ninc+=len(d["inquiries"])
        case["sides"].append(dict(initial=[p.tolist(),e.tolist()],arms=rows))
    if fam=="twins":
        for ix,side in enumerate(case["sides"]):
            prog=side["arms"]["active"]["first"]["prog"];pp,ee=sides[1-ix]
            pr=snap(LANG,prog,pp,ee,seed);case["cross"].append(pr);evaljobs+=pr["jobs"];evalticks+=pr["ticks"]
    with gzip.open(O/"data"/f"{i}_{seed}.json.gz","xt",encoding="utf8",compresslevel=3) as z:json.dump(case,z,separators=(",",":"),allow_nan=False)
    return np.array([len(sides),jobs,ticks,evaljobs,evalticks,reads,ninc])
def main():
    O.mkdir();(O/"data").mkdir();l=Language();torch.save(l.net.state_dict(),O/"frozen.pt")
    src=[HERE/f for f in ("MATH.md","contract.json","mechanism.py","relay.py","study.py","test_math.py")]+[V250/"program.py",V250/"run1/model.pt"]
    pins={str(p):sha(p) for p in src};put(O/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins,frozen_sha256=sha(O/"frozen.pt")))
    idx=[(i,k) for k in range(max(C["groups"].values())) for i,f in enumerate(F) if k<C["groups"][f]]
    count=np.zeros(7,dtype=int);start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,row in enumerate(pool.map(run_case,idx,chunksize=3),1):
            count+=row
            if i%104==0:print(f"{i}/{len(idx)} cases {time.perf_counter()-start:.1f}s",flush=True)
    assert all(sha(p)==v for p,v in pins.items())
    out=dict(zip(("worlds","operating_jobs","operating_stage_calls","separate_eval_jobs","eval_stage_calls","paid_receipt_reads","inquiries"),map(int,count)))
    out.update(independent_cases=len(idx),twin_pairs=C["groups"]["twins"],trial_jobs=18*out["inquiries"],parameter_updates=0,elapsed_s=time.perf_counter()-start)
    put(O/"native.json",out);print(json.dumps(out),flush=True)
if __name__=="__main__":main()
