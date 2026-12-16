"""Fresh online practice + held tests. All three outcomes come from the simulator."""
import gzip,json,sys,time,traceback
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from random import Random
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2]
P332=HERE.parent/"prospective_execution_v332"
sys.path.insert(0,str(P332))
import runner332 as old
from source import all_jobs,restore,v
from rfl_feedback_training_v331 import Features,GRU,SeqPolicy,relation,kind
from rfl_prospective_execution_v332 import OnDecision
from rfl_matched_applicability_v333 import Proposals,Reader,choose
import numpy as np
import torch
C=json.loads((HERE/"contract.json").read_bytes());A=tuple(C["arms"]);G,PAIR,POOL,CTX=A
O=HERE/"run1"
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)
def utc():return datetime.now(timezone.utc).isoformat()
def sign(y,z):return (0,1,-1)[kind(y,z)]
def slots(seed,n):
    s=(["positive","at0","positive","at1"]*(n//4+1))[:n]
    Random(seed).shuffle(s);return s

class Slot:
    def __init__(self,ex,r,mode,test,side,phase):
        self.ex,self.r,self.mode,self.test,self.side,self.phase=ex,r,mode,test,side,phase;self.pending=None
    def decide(self,f,h,mode):
        u=self.ex.proposals(f,h)
        hit=u.old[0]>1.e-12 if self.mode=="positive" else len(h)==int(self.mode[-1])
        if not hit:return None,None
        assert self.pending is None
        scores=self.ex.forecasts(u,f,h)
        self.pending=(f,tuple(h),u)
        self.ex.emit("offer",phase=self.phase,root=self.r,t=f.now.tick,visible=f.now.current,b=f.now.action,
                     mode=self.mode,prior_ticks=[j.now.tick for j in h],actions=u.actions,
                     latent=u.latent.tolist(),old=u.old.tolist(),scores=scores,
                     choices={m:choose(s) for m,s in scores.items()},first_executed=self.side)
        return u.actions[self.side],None

class Experiment(old.Experiment):
    def __init__(self,i,job):
        self.i=i;self.seed=C["seed_start"]+i
        self.ps,self.plan,self.token,self.act,hand,self.parent=restore(job);self.depth=len(self.plan.layers)
        prev=read(P332/"run1"/f"{i}.json")
        self.features=Features(hand.snapshot().book);net=GRU(32)
        net.load_state_dict(torch.load(P332/"run1"/f"{i}_live_all.pt",map_location="cpu",weights_only=True))
        self.prior=SeqPolicy(self.features,net,0.035)
        assert self.prior.weights()==prev["final"]["live_all"]
        self.inherited=prev["installed"]["live_all"];self.online=self.prior.snapshot()
        self.proposals=Proposals(self.prior)
        self.readers={m:Reader(self.proposals,m!=POOL) for m in (PAIR,POOL,CTX)}
        self.models={G:self.online,**self.readers,"prior":self.prior}
        self.arena=v.ChangingArena(self.seed);self.world=("ordinary","thermal_change")[i%2]
        self.arena.set_world(self.world);self.banks={}
        for k,(off,n) in C["banks"].items():
            grouped=v.roots(self.arena,off,C["zones"],n)
            self.banks[k]=[grouped[z*n+j] for j in range(n) for z in range(3)]
        union=sum(self.banks.values(),[]);assert len(union)==len(set(union))
        self.modes={r:m for i,(name,rows) in enumerate(self.banks.items()) if name in ("triple","pair_extra","held") for r,m in zip(rows,slots(self.seed*19+77*i,len(rows)),strict=True)}
        self.count=Counter();self.bill={m:Counter() for m in A};self.seq=0
    def original(self,r,phase,k=None,charge=(),role="shared",tag="base"):
        return self.runplan(r,self.plan.add(v.Layer("scan")),phase,tag,role,k=k,charge=charge)
    def forecasts(self,u,f,h):
        return {"prior":u.old.tolist(),G:[self.online.view(f,h,a)[0] for a in u.actions],
                **{m:p.scores(u).tolist() for m,p in self.readers.items()}}
    def receipt(self,q,b,trial):
        return v.observed(q,b,trial)
    def strong_trial(self,r,k):
        def send(s,unused):
            self.emit("online_commit",root=r,t=s.question.frame.now.tick,b=s.question.frame.now.action,
                      a=s.question.action,forecast=s.value)
        readout=OnDecision(self.online,send)
        row=self.policy(r,G,readout,"train","own",k=k,charge=(G,))
        return row,readout.issued
    def three(self,r,common,side,phase,k):
        train=phase=="train";trip=(POOL,CTX) if train and common else ()
        basecharge=(*trip,G,PAIR) if train else ()
        firstcharge=(*trip,PAIR) if train else ()
        scout=Slot(self,r,self.modes[r],common,side,phase)
        first=self.policy(r,"shared",scout,phase,"probe_first",k=k,charge=firstcharge)
        if train:on,issued=self.strong_trial(r,k)
        b=self.original(r,phase,k,basecharge);other=None
        received={};qb={}
        if scout.pending:
            f,h,u=scout.pending
            qb={j:v.Question(f,act) for j,act in enumerate(u.actions)}
            received[side]=self.receipt(qb[side],b,first)
            if common:
                j=1-side
                other=self.runplan(r,self.plan.add(v.Layer("fixed",at=f.now.tick,action=u.actions[j])),
                                   phase,"probe_other","shared",k=k,charge=trip)
                received[j]=self.receipt(qb[j],b,other)
        else:
            assert first["trace"]==b["trace"]
            if common:
                other=self.original(r,phase,k,trip,tag="probe_other")
                assert other["trace"]==b["trace"]
        self.emit("outcomes",root=r,phase=phase,k=k,common=common,side=side,Z=b["result"],
                  Ys={j:fact.changed for j,fact in received.items()})
        return scout,b,received,((on,issued) if train else None)
    def practice(self,r,common,side,k,w):
        u,b,facts,(on,ox)=self.three(r,common,side,"train",k)
        if w is not None:self.policy(w,CTX,self.readers[CTX],"witness","before",k=k)
        updates={}
        if u.pending:
            f,h,menu=u.pending
            groups=[(PAIR,[side])]+([(POOL,[0,1]),(CTX,[0,1])] if common else [])
            for m,idx in groups:
                q=self.readers[m];lab=[sign(facts[j].changed,b["result"]) for j in idx]
                before=q.scores(menu).tolist();q.learn(menu,idx,lab)
                updates[m]=dict(idx=idx,labels=lab,before=before,after=q.scores(menu).tolist())
        if w is not None:self.policy(w,CTX,self.readers[CTX],"witness","after",k=k)
        op=0
        if ox is not None:
            fact=self.receipt(ox.question,b,on)
            self.online.paid(self.features(ox.question.frame,ox.history),fact);op=1
        else:assert on["trace"]==b["trace"]
        points=v.frames(b,self.depth)
        self.online.natural([self.features(f,points[:i]) for i,f in enumerate(points)],b["result"])
        self.emit("learn",root=r,k=k,readers=updates,online_paid=op,online_natural=int(bool(points)),witness=w)
    def curve(self,k):
        for r in self.banks["curve"]:
            if k==0:
                self.original(r,"curve",0)
                self.policy(r,"prior",self.prior,"curve","policy",k=0)
            else:
                for m in A:self.policy(r,m,self.models[m],"curve","policy",k=k)
        self.emit("checkpoint",k=k,bills={m:dict(c) for m,c in self.bill.items()})
    def finish(self):
        pair={m:{"draft":[],"current":[]} for m in A};cost={m:Counter() for m in A}
        for r in self.banks["panel"]:
            p=self.policy(r,"prior",self.prior,"panel","prior") if self.inherited=="draft" else self.original(r,"panel")
            for m in A:
                row=self.policy(r,m,self.models[m],"panel","draft")
                pair[m]["draft"].append(row["result"]);pair[m]["current"].append(p["result"])
                cost[m].update(draft=len(row["trace"]),current=len(p["trace"]))
        kept={}
        for m in A:
            dec=v.select({k:tuple(val) for k,val in pair[m].items()},dict(cost[m]),("draft","current"))
            kept[m]=dec["role"];self.emit("select",arm=m,decision=dec)
        for j,r in enumerate(self.banks["held"]):
            self.three(r,True,j%2,"held",None)
            self.policy(r,"prior",self.prior,"held","policy")
            for m in A:
                self.policy(r,m,self.models[m],"held","policy")
                if kept[m]=="draft":self.policy(r,m,self.models[m],"held","installed")
                elif self.inherited=="draft":self.policy(r,m,self.prior,"held","installed")
                else:self.original(r,"held",role=m,tag="installed")
        return kept
    def study(self):
        self.emit("origin",life=self.i,seed=self.seed,world=self.world,banks=self.banks,initial=self.prior.weights(),
                  incumbent=self.inherited,token=self.token,parent=self.parent)
        self.curve(0);k=0
        for block in range(8):
            common=self.banks["triple"][6*block:6*block+6]
            extras=self.banks["pair_extra"][3*block:3*block+3]
            sides=[0,1]*3;Random(self.seed*53+block).shuffle(sides)
            for j,r in enumerate(common):
                k+=1;serial=block*6+j+1
                w=self.banks["witness"][serial//4-1] if serial%4==0 else None
                self.practice(r,True,sides[j],k,w)
                if j%2:
                    k+=1; self.practice(extras[j//2],False,(3*block+j//2)%2,k,None)
            assert all(self.bill[m]["episodes"]==18*(block+1) for m in A)
            if block+1 in C["checkpoints"]:self.curve(block+1)
        kept=self.finish()
        for m,p in self.readers.items():
            np.savez(O/f"{self.i}_{m}.npz",w=p.w,P=p.P)
        torch.save(self.online.net.state_dict(),O/f"{self.i}_online.pt")
        result=dict(life=self.i,counts=self.count,bill=self.bill,kept=kept,previous=self.inherited,
                    ref_sha=self.prior.weights(),online_end=self.online.weights(),online_steps=self.online.updates,
                    readers={m:dict(roots=p.roots,answers=p.answers) for m,p in self.readers.items()})
        self.emit("end",**result);return result

def main():
    O.mkdir()
    prev=read(P332/"run1"/"start.json")
    files=[HERE/"contract.json",HERE/"MODEL.md",Path(__file__),REPO/"src/rfl_matched_applicability_v333/__init__.py",
           P332/"runner332.py",P332/"run1/start.json",P332/"run1/exit.json",
           *(P332/"run1"/(str(i)+ext) for i in C["source_indices"] for ext in (".json","_live_all.pt"))]
    pins={str(p.relative_to(REPO)):v.digest(p) for p in files}
    assert read(P332/"run1/exit.json")["complete"] and all(v.digest(REPO/p)==sha for p,sha in prev["inputs"].items())
    save(O/"start.json",dict(utc=utc(),contract=C,inputs=pins,torch=torch.__version__,python=sys.version))
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    done=[];total=Counter();t=time.monotonic();ok=False
    try:
        jobs=all_jobs()
        for i in C["source_indices"]:
            ex=Experiment(i,jobs[i])
            with gzip.open(O/f"{i}.jsonl.gz","xt",encoding="utf8",compresslevel=2) as f:
                ex.log=f;out=ex.study()
            save(O/f"{i}.json",out);total.update(ex.count);done.append(i)
            print("sealed",i,dict(ex.count),flush=True)
        assert total["episodes"]<=C["limits"]["physical_trajectories"] and total["steps"]<=C["limits"]["physical_steps"]
        assert all(v.digest(REPO/p)==h for p,h in pins.items());ok=True
    except Exception:
        (O/"failure.txt").write_text(traceback.format_exc(),encoding="utf8");raise
    finally:save(O/"exit.json",dict(complete=ok,lives=done,counts=total,seconds=time.monotonic()-t,utc=utc()))
if __name__=="__main__":main()
