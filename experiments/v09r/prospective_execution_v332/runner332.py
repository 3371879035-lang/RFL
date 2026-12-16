"""Paired streaming experiment; all live choices physically precede this root's reference run."""
import gzip
import json
import sys
import time
import traceback
from collections import Counter,defaultdict
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
from random import Random

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V331=HERE.parent/"feedback_trial_training_v331"
sys.path.insert(0,str(V331))
from source import restore,all_jobs,v
import torch
from rfl_feedback_training_v331 import SeqPolicy,Features,GRU,NAMES,kind,relation
from rfl_prospective_execution_v332 import OnDecision,Issued,hindsight,marginal_paid
C=json.loads((HERE/"contract.json").read_bytes())
A=tuple(C["arms"]); H=A[0]; LIVE=A[1:]
OUT=HERE/"run1"
def utc():return datetime.now(timezone.utc).isoformat()
def save(path,x):
    with path.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def read(p):return json.loads(p.read_bytes())

class Experiment:
    def __init__(self,i,job,parents):
        self.i=i;self.seed=C["seed_start"]+i
        self.ps,self.plan,self.token,self.act,hand,self.parent=restore(job)
        self.depth=len(self.plan.layers)
        rec=parents[i];assert (rec["life"],rec["token"])==(i,self.token)
        assert rec["groups"]["gru"]["adopt_draft"]==0
        fitted=next(x for x in rec["training"] if x.get("arm")=="gru")
        self.features=Features(hand.snapshot().book)
        net=GRU(32); self.checkpoint=V331/"run1"/f"{i}_gru.pt"
        net.load_state_dict(torch.load(self.checkpoint,map_location="cpu",weights_only=True))
        self.start=SeqPolicy(self.features,net,0.035);self.start.updates=fitted["steps"]
        assert self.start.weights()==fitted["final"] and sum(p.numel() for p in net.parameters())==8020
        self.models={m:self.start.snapshot() for m in A}
        self.arena=v.ChangingArena(self.seed);self.world=("ordinary","thermal_change")[i%2]
        self.arena.set_world(self.world);self.banks={}
        for k,(off,n) in C["banks"].items():
            gr=v.roots(self.arena,off,C["zones"],n)
            self.banks[k]=[gr[first*n+j] for j in range(n) for first in range(len(C["zones"]))]
        union=sum(self.banks.values(),[]);assert len(set(union))==len(union)
        self.count=Counter();self.bill={m:Counter() for m in A}
        self.seq=0
    def emit(self,event,**row):
        self.log.write(json.dumps(dict(seq=self.seq,event=event,**row),separators=(",",":"),allow_nan=False)+"\n")
        self.seq+=1
    def runplan(self,root,plan,phase,tag,arm="shared",k=None,charge=()):
        row=v.execute(self.arena,[],root,self.ps,plan,self.act,tag)
        steps=len(row["trace"])
        self.count["episodes"]+=1;self.count["steps"]+=steps
        for m in charge:self.bill[m].update(episodes=1,steps=steps)
        self.emit("path",root=root,phase=phase,arm=arm,tag=tag,k=k,charged=charge,Z=row["result"],trace=row["trace"],
                  seen=[(t,a) for t,l in enumerate(row["route"]) for ix,a in l["seen"] if ix==self.depth],
                  judgments=[(j["at"],j["before"],j["action"],j["belief"]) for y in row["route"] for j in y["talk"] if j["layer"]==self.depth])
        return row
    def anchor(self,r,phase,**kwargs):
        row=self.runplan(r,self.plan.add(v.Layer("scan")),phase,"incumbent",**kwargs)
        return row,v.frames(row,self.depth)
    def policy(self,r,m,p,phase,tag,**kwargs):
        return self.runplan(r,self.plan.add(v.Layer("readout",p)),phase,tag,m,**kwargs)
    def fixed(self,r,m,issue,phase,tag,**kwargs):
        q=issue.question
        return self.runplan(r,self.plan.add(v.Layer("fixed",at=q.frame.now.tick,action=q.action)),phase,tag,m,**kwargs)
    def make_issue(self,r,m):
        def commit(issued,condition):
            q=issued.question
            self.emit("commit",root=r,arm=m,issued_by=issued.method,tick=q.frame.now.tick,base=q.frame.now.action,
                      action=q.action,visible=q.frame.now.current,prior_ticks=[h.now.tick for h in issued.history],
                      marginal=issued.marginal,value=issued.value,conditional=condition)
        return commit
    def practice(self,r,j):
        self.emit("begin_root",root=r,j=j)
        issued={};traces={}
        # No baseline episode/result, reference trajectory or precomputed site menu exists yet for this r.
        for m in LIVE:
            live=OnDecision(self.models[m],self.make_issue(r,m))
            traces[m]=self.policy(r,m,live,"train","trial",k=j,charge=[m])
            issued[m]=live.issued
        base,points=self.anchor(r,"train",k=j,charge=A)
        z=base["result"]
        if points and z!=3:
            issued[H]=hindsight(self.models[H],points,z,self.make_issue(r,H))
            traces[H]=self.fixed(r,H,issued[H],"train","trial",k=j,charge=[H])
        else:
            # The second task remains a real ordinary policy execution on successes, not a fake contrast.
            handoff=OnDecision(self.models[H],self.make_issue(r,H),"ordinary")
            traces[H]=self.policy(r,H,handoff,"train","trial",k=j,charge=[H]);issued[H]=handoff.issued
        ordinary=[self.features(f,points[:k]) for k,f in enumerate(points)]
        w=self.banks["witness"][j//2-1] if j%2==0 else None
        for m in A:
            policy=self.models[m];ix=issued[m];pre=policy.snapshot() if w is not None else None
            y=traces[m]["result"];update=False
            age=policy.updates
            if ix is None:
                assert base["trace"]==traces[m]["trace"] and y==z
                self.emit("keep",root=r,arm=m,j=j,Z=z,no_untested_target=True)
            else:
                q=ix.question; pos=next(k for k,f in enumerate(points) if f==q.frame)
                assert ix.history==tuple(points[:pos])
                f=v.observed(q,base,traces[m])
                inp=self.features(q.frame,ix.history)
                pred=policy.view(q.frame,ix.history,q.action)[1]
                assert tuple(pred)==ix.marginal
                cond=policy.view(q.frame,ix.history,q.action,z)[1]
                update=z!=3 or m in ("live_all","live_marginal")
                loss=None
                if update:
                    if m=="live_marginal":loss=marginal_paid(policy,inp,f)
                    else:policy.paid(inp,f)
                value2,after=policy.view(q.frame,ix.history,q.action)
                self.emit("feedback",root=r,arm=m,j=j,t=q.frame.now.tick,a=q.action,b=q.frame.now.action,
                          Z=z,Y=y,d=NAMES[kind(y,z)],relation=relation(y,z),did_update=update,
                          read_value=ix.value,read_marginal=pred,read_conditional=cond,post_marginal=after,
                          post_value=value2,marginal_loss=loss,paired_steps=policy.updates-age)
            assert policy.updates-age==int(update)
            if w is not None:
                for p,name in ((pre,"before"),(policy,"after")):
                    self.policy(w,m,p,"witness",name,k=j)
                self.emit("witness_link",arm=m,root=r,witness=w,j=j,updated=update)
            policy.natural(ordinary,z)
            self.emit("natural",arm=m,root=r,j=j,n=len(ordinary),steps=policy.updates-age-int(update),updates=policy.updates)
        assert len({self.bill[m]["episodes"] for m in A})==1
    def curve(self,k):
        for r in self.banks["curve"]:
            if k==0:
                self.anchor(r,"curve",k=0)
                self.policy(r,"shared",self.start,"curve","start",k=0)
            else:
                for m in A:self.policy(r,m,self.models[m],"curve","draft",k=k)
        self.emit("checkpoint",k=k,bill={m:dict(x) for m,x in self.bill.items()},weights={m:self.models[m].weights() for m in A})
    def finish(self):
        pro={m:defaultdict(list) for m in A};cost={m:Counter() for m in A}
        for r in self.banks["panel"]:
            b,points=self.anchor(r,"panel")
            for m,p in self.models.items():
                q=self.policy(r,m,p,"panel","draft")
                pro[m]["current"].append(b["result"]);pro[m]["draft"].append(q["result"])
                cost[m].update(current=len(b["trace"]),draft=len(q["trace"]))
        kept={}
        for m in A:
            dec=v.select({k:tuple(z) for k,z in pro[m].items()},dict(cost[m]),("draft","current"))
            kept[m]=dec["role"];self.emit("select",arm=m,decision=dec)
            torch.save(self.models[m].net.state_dict(),OUT/f"{self.i}_{m}.pt")
        for r in self.banks["held"]:
            b,points=self.anchor(r,"held")
            self.policy(r,"shared",self.start,"held","start")
            for m,p in self.models.items():
                self.policy(r,m,p,"held","draft")
                if kept[m]=="draft":self.policy(r,m,p,"held","installed")
                else:self.runplan(r,self.plan,"held","installed",m)
            if not points:continue
            opts=[(f,tuple(points[:k]),a) for k,f in enumerate(points) for a in range(4) if a!=f.now.action]
            f,h,a=Random(self.seed*1000003+r).choice(opts)
            preds={m:p.view(f,h,a) for m,p in {"start":self.start,**self.models}.items()}
            self.emit("common_forecast",root=r,t=f.now.tick,b=f.now.action,a=a,predictions=preds)
            ix=Issued(v.Question(f,a),h,preds["start"][1],preds["start"][0],"matched_probe")
            y=self.fixed(r,"shared",ix,"held","common_probe")
            fact=v.observed(ix.question,b,y)
            self.emit("common_answer",root=r,Z=fact.native,Y=fact.changed,relation=relation(fact.changed,fact.native))
        return kept
    def study(self):
        self.emit("origin",life=self.i,seed=self.seed,token=self.token,source=self.parent,
                  weights=self.start.weights(),updates=self.start.updates,world=self.world,banks=self.banks)
        self.curve(0)
        for j,r in enumerate(self.banks["train"],1):
            self.practice(r,j)
            if j in C["checkpoints"]:self.curve(j)
        kept=self.finish()
        assert all(b["episodes"]==C["limits"]["logical_training_episodes_per_arm_per_life"] for b in self.bill.values())
        out=dict(life=self.i,counts=self.count,bill=self.bill,installed=kept,initial=self.start.weights(),
                 final={m:self.models[m].weights() for m in A},updates={m:self.models[m].updates-self.start.updates for m in A})
        self.emit("end",**out)
        return out

def main():
    OUT.mkdir()
    assert read(V331/"run1/exit.json")["complete"]
    parents=read(V331/"run1/by_life.json")
    prev=read(V331/"run1/start.json")
    assert all(v.digest(REPO/k)==h for k,h in prev["inputs"].items())
    files=[Path(__file__),HERE/"MODEL.md",HERE/"contract.json",REPO/"src/rfl_prospective_execution_v332/__init__.py",
           V331/"source.py",V331/"run1/by_life.json",V331/"run1/start.json",REPO/"src/rfl_feedback_training_v331/__init__.py",
           *(V331/"run1"/f"{i}_gru.pt" for i in C["source_indices"])]
    pins={str(p.relative_to(REPO)):v.digest(p) for p in files}
    save(OUT/"start.json",dict(utc=utc(),python=sys.version,torch=torch.__version__,inputs=pins,contract=C))
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    done=[];t=time.monotonic();tot=Counter();ok=False
    try:
        jobs=all_jobs()
        for i in C["source_indices"]:
            run=Experiment(i,jobs[i],parents)
            with gzip.open(OUT/f"{i}.jsonl.gz","xt",encoding="utf8",compresslevel=2) as s:
                run.log=s; result=run.study()
            save(OUT/f"{i}.json",result);done.append(i);tot.update(result["counts"])
            print(f"sealed life {i}: {run.count['episodes']} actual episodes, {run.count['steps']} steps",flush=True)
        assert tot["episodes"]<=C["limits"]["physical_trajectory_cap"] and tot["steps"]<=C["limits"]["environment_step_cap"]
        assert all(v.digest(REPO/x)==h for x,h in pins.items())
        ok=True
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally: save(OUT/"exit.json",dict(complete=ok,lives=done,counts=dict(tot),utc=utc(),seconds=time.monotonic()-t))
if __name__=="__main__":main()

