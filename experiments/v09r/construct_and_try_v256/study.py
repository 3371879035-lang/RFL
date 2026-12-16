import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from datetime import datetime,timezone
import gzip,json,hashlib,time
import numpy as np,torch
from learner import EvidenceNet,Learner,Program,ROOT,select_parts,whole_verdict,FULL,PLAN,EXEC
from relay import Relay
C=json.loads((ROOT/"contract.json").read_bytes());D=ROOT/"run1";KERNEL=None
def write(p,z):
    with p.open("x",encoding="utf8") as f:json.dump(z,f,indent=2,ensure_ascii=False,allow_nan=False)
def plant(seed,fi):
    r=np.random.default_rng(np.random.SeedSequence([256821,seed,fi]))
    xs=np.arange(16);bits=(xs[:,None]>>np.arange(4))&1;key=r.permutation(4);a=int(r.integers(16));v=int(r.integers(1,5));owner=int(r.integers(2));other=1-owner
    h=np.zeros((2,2,16),int);fam=C["families"][fi];meta={}
    def simple():
        ids=r.permutation(4)[:int(r.integers(1,3))];z=int(r.integers(16))
        return np.all(bits[:,ids]==bits[z,ids],axis=1)*int(r.integers(1,5))
    if fam=="simple":h[:,owner]=simple()
    elif fam=="legacy_three":
        h[:,owner]=v*((bits[:,key[:3]].sum(axis=1)%2)==int(r.integers(2)))
    elif fam=="new_table":
        k=int(r.integers(2,5));ix=key[:k];lookup=r.integers(5,size=2**k)
        h[:,owner]=lookup[bits[:,ix]@(1<<np.arange(k))];h[:,other]=simple();meta=dict(drawn_arity=k)
    elif fam=="offsetting":
        i,j,k=key[:3];h[:,owner]=v*(bits[:,i]==bits[a,i]);h[:,other]=(-v*((bits[:,j]==bits[a,j])|(bits[:,k]==bits[a,k])))%5
    elif fam=="hidden":h[1,owner]=v*(bits[:,key[0]]==bits[a,key[0]])
    return h,meta

def schedule(seed):
    r=np.random.default_rng(np.random.SeedSequence([256777,seed]));contexts=r.permutation(16).tolist();support=contexts[:12]
    arc=[(int(x),int(s),int(r.integers(5)),int(r.integers(2))) for x,s in zip(r.permutation(support)[:8],r.permutation([0,0,1,1,1,2,2,2]))]
    xx=list(r.permutation(support))+list(r.permutation(support))
    live=[(int(x),int(s),int(r.integers(5)),int(r.integers(2))) for x,s in zip(xx,r.permutation([0,1,2]*8))]
    slots=[dict(tie=r.random(8).tolist(),pgoal=r.integers(5,size=8).tolist(),pstate=r.integers(2,size=8).tolist(),nom=r.random(2).tolist(),
        local=r.permutation(support).tolist(),whole=r.permutation(support).tolist(),goals=r.integers(5,size=(2,3,3)).tolist(),states=r.integers(2,size=(2,3,3)).tolist()) for t in live]
    return contexts,arc,live,slots
class Station:
    def __init__(self,h):self.h=h;self.env=Relay(*h[0])
    def deliver(self,p,x,g,s,u):
        self.env.p,self.env.e=self.h[u];return self.env.deliver(x,g,s,p.commands(x))

def stream(arm,h,seed,public):
    ctx,arc,live,slots=public;k=KERNEL
    a=Learner(k,ctx[:12],mode="closed" if arm=="closed_whole" else "exact" if arm=="exact_whole" else "grow",random_probe=arm=="grow_random_whole")
    bench=Station(h);events=[];incidents=[];routine=[];programs=[];index={};genuine_tests=0
    def number(p):
        if p not in index:index[p]=len(programs);programs.append(p)
        return index[p]
    def job(p,x,s,g,u):
        f=bench.deliver(p,int(x),int(g),int(s),int(u));a.see(f)
        events.append([*f.row(),number(p),int(u)]);return f
    def pairs(base,candidate,pan,u,phase):
        out=[]
        for i,x in enumerate(pan):
            for s in (FULL,PLAN,EXEC):
                g=u["goals"][phase][i][s];ext=u["states"][phase][i][s]
                out.append((job(base,x,s,g,ext),job(candidate,x,s,g,ext)))
        return out
    for x,s,g,u in arc:job(a.deployed,x,s,g,u)
    for t,(x,s,g,ext) in enumerate(live):
        f=job(a.deployed,x,s,g,ext);routine.append(f.event)
        if not f.failed or len(incidents)>=4:continue
        u=slots[t];base=a.deployed;used=set();qs=[]
        for j in range(8):
            ch,score=a.acquire(used,u["tie"][j]);alt,_=a.acquire(used,u["tie"][j],old=True)
            part,xx=ch;pre=a.predict(part,xx);q=job(base,xx,part+1,u["pgoal"][j],u["pstate"][j])
            qs.append(dict(ref=q.event,pre=pre,post=a.predict(part,xx),closed_same_history=alt,dis=score));used.add(ch)
        prop,desc=a.nominate(u["nom"]);ip=number(prop);panel=[x]+[v for v in u["local"] if v!=x][:2]
        local=pairs(base,prop,panel,u,0);q,parts=select_parts(base,prop,local);iq=number(q)
        finalpanel=a.whole_panel(base,q,panel,u["whole"])
        # Freeze the complete selected object. Only THIS object is used for every prospective
        # trial, then either THIS object or its actual incumbent is installed. No post-test splice.
        tried=q;whole=pairs(base,tried,finalpanel,u,1)
        decision,restored,broke=whole_verdict(base,tried,whole)
        a.deployed=tried if (arm=="grow_parts" or decision=="supported") else base
        assert a.deployed is tried or a.deployed is base
        if a.deployed!=base:assert a.deployed is tried;genuine_tests+=1
        incidents.append(dict(t=t,trigger=f.event,queries=qs,before=number(base),proposal=ip,descriptions=desc,local_panel=panel,
             local_pairs=[(p.event,q0.event) for p,q0 in local],parts=parts,selected=iq,whole_panel=finalpanel,
             whole_pairs=[(p.event,q0.event) for p,q0 in whole],tested=number(tried),verdict=decision,restored=restored,new_failures=broke,
             after=number(a.deployed),shadow_verdict_ignored=arm=="grow_parts"))
    val=Station(h);assess=[]
    for p in programs:
        z=[]
        for u in (0,1):
            ys=[]
            for x in range(16):
                row=[]
                for s in (0,1,2):
                    goal=(seed+3*x+s+u)%5;row.append(val.deliver(p,x,goal,s,u).out)
                ys.append(row)
            z.append(ys)
        assess.append(z)
    return dict(events=events,live=routine,investigations=incidents,programs=[p.layers for p in programs],last=number(a.deployed),external=assess,
        operating_jobs=bench.env.events,operating_stages=bench.env.ticks,eval_jobs=val.env.events,eval_stages=val.env.ticks,actual_writes=genuine_tests)
def case(k):
    global KERNEL
    if KERNEL is None:torch.set_num_threads(1);KERNEL=EvidenceNet()
    seed=C["seed_start"]+k;pub=schedule(seed);sz=np.zeros(6,dtype=np.int64)
    for fi,fam in enumerate(C["families"]):
        h,meta=plant(seed,fi);v=dict(seed=seed,family=fam,contexts=pub[0],external_plant=h.tolist(),meta=meta,arms={})
        for arm in C["arms"]:
            w=stream(arm,h,seed,pub);v["arms"][arm]=w
            sz+=np.array([w[t] for t in ("operating_jobs","operating_stages","eval_jobs","eval_stages","actual_writes")]+[len(w["investigations"])])
        with gzip.open(D/"data"/f"{k:02d}_{fam}.json.gz","xt",encoding="utf8",compresslevel=3) as f:json.dump(v,f,separators=(",",":"),allow_nan=False)
    return sz
def main():
    D.mkdir();(D/"data").mkdir();k=EvidenceNet()
    torch.save(k.state_dict(),D/"frozen.pt")
    old=ROOT.parent/"evidence_to_revision_v255";orig=ROOT.parent/"factor_trial_v250"
    paths=[ROOT/n for n in ("MATH.md","contract.json","learner.py","study.py","test_model.py")]+[old/n for n in ("mechanism.py","relay.py")]+[orig/n for n in ("program.py","run1/model.pt")]
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    pins={str(p):sha(p) for p in paths}
    write(D/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins,frozen=sha(D/"frozen.pt"),parameters=sum(v.numel() for v in k.parameters()),trainable=sum(v.numel() for v in k.parameters() if v.requires_grad)))
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=C["resources"]["workers"]) as pool:
        count=np.zeros(6,int)
        for n,v in enumerate(pool.map(case,range(C["base_seeds"]),chunksize=1),1):
            count+=v
            if n%16==0:print("base seeds",n,"seconds",round(time.perf_counter()-start,2),flush=True)
    assert all(sha(p)==v for p,v in pins.items())
    out=dict(zip(("operating_jobs","operating_stages","external_jobs","external_stages","actual_writes","investigations"),map(int,count)))
    assert out["operating_jobs"]<=C["resources"]["max_operating_jobs"] and out["external_jobs"]<=C["resources"]["max_eval_jobs"]
    out.update(base_seeds=C["base_seeds"],worlds=C["base_seeds"]*len(C["families"]),streams=C["base_seeds"]*len(C["families"])*len(C["arms"]),optimizer_steps=0,elapsed_seconds=time.perf_counter()-start)
    write(D/"native.json",out);print(json.dumps(out))
if __name__=="__main__":main()
