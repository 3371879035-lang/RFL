"""One prospective paired pilot. Run from this directory with the v09 Python."""
import gzip
import hashlib
import json
import sys
import time
import traceback
from collections import Counter,defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from random import Random
from pathlib import Path

from source import HERE, REPO, all_jobs, restore, v
from qwen_local import ask,identity
import torch
from rfl_feedback_training_v331 import (Features, HandPolicy, GRU, SeqPolicy, NAMES, kind,
                                        relation, signed)
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=tuple(C["arms"])
OUT=HERE/"run1"
def record(path,o):
    with path.open("x",encoding="utf8") as out: json.dump(o,out,ensure_ascii=False,indent=2,allow_nan=False)
def stamp(): return datetime.now(timezone.utc).isoformat()

class Life:
    def __init__(self,i,job):
        self.i=i
        self.seed=C["seed_start"]+i
        self.rng=Random(self.seed)
        self.arena=v.ChangingArena(self.seed)
        self.world=("ordinary","thermal_change")[i%2]
        self.arena.set_world(self.world)
        self.banks={}
        for key,b in C["bank_offsets"].items():
            # Interleave, rather than presenting a block of a single zone.
            n=C["per_zone"][key]
            allr=v.roots(self.arena,b,C["zones"],n)
            self.banks[key]=[allr[j*n+k] for k in range(n) for j in range(3)]
        self.ps,self.plan,self.token,self.action,self.hand,self.parent=restore(job)
        self.d=len(self.plan.layers)
        self.feats=Features(self.hand.snapshot().book)
        self.count=Counter()
        self.memo={m:[] for m in ARMS}
        self.ix=0
    def emit(self,event,**kw):
        self.log.write(json.dumps(dict(seq=self.ix,event=event,**kw),separators=(",",":"),allow_nan=False)+"\n")
        self.ix+=1
    def journey(self,r,g,why,plan=None):
        # Execution receives the world; the actor receives only the visible live trace.
        row=v.execute(self.arena,[],r,self.ps,plan if plan is not None else self.plan,self.action,why)
        t=len(row["trace"])
        self.count["physical_episodes"]+=1; self.count["physical_steps"]+=t
        for m in g:
            self.count[m+"_episodes"]+=1; self.count[m+"_steps"]+=t
        self.emit("journey",root=r,arms=g,purpose=why,z=row["result"],trace=row["trace"],
                  actions=[(x["at"],x["before"],x["action"],x["belief"]) for y in row["route"]
                           for x in y["talk"] if x["layer"]==self.d])
        return row
    def base(self,r,g,why):
        z=self.journey(r,g,why,self.plan.add(v.Layer("scan")))
        return z,v.frames(z,self.d)
    def alt(self,z,m,q,label):
        other=self.journey(z["case"],m,label,self.plan.add(v.Layer("fixed",at=q.frame.now.tick,action=q.action)))
        return v.observed(q,z,other)
    def execute_policy(self,r,m,p,why):
        return self.journey(r,[m],why,self.plan if p is None else self.plan.add(v.Layer("readout",p)))
    @staticmethod
    def menu(points):
        return [(v.Question(f,b),points[:i]) for i,f in enumerate(points) for b in v.ACTIONS if b!=f.now.action]
    @staticmethod
    def code(q):return f"t{q.frame.now.tick}-a{q.action}"
    @staticmethod
    def mem(f,pred):
        return dict(t=f.q.frame.now.tick,state=f.q.frame.now.current,base_action=f.q.frame.now.action,
                    trial=f.q.action,expected=pred,Z=f.native,Y=f.changed)
    def acquisition(self,m,root,b,points,choices,policy,slot):
        z=b["result"]
        ranked=[]
        for q,h in choices:
            score,vec=policy.view(q.frame,h,q.action,z)
            ranked.append((score,q,h,vec))
        best=max(ranked,key=lambda x:x[0])
        native=self.code(best[1])
        offered={self.code(q):(s,q,h,ps) for s,q,h,ps in ranked}
        if m=="gru_qwen" and slot==2:
            reply=ask(points,offered,z,self.memo[m][-5:],self.seed+root)
            self.emit("llm",arm=m,root=root,slot=slot,**reply)
            if not reply["valid"]:
                self.emit("unused_slot",arm=m,root=root,slot=slot,reason="invalid Qwen proposal")
                return None
            y=reply["parsed"]
            score,q,h,ps=offered[y["edit"]]
            expected=y["expect"]
        else:
            score,q,h,ps=best
            expected=NAMES[max(range(3),key=lambda j:ps[j])] if ps is not None else None
        self.emit("ask",root=root,arm=m,slot=slot,edit=self.code(q),native_edit=native,
                  expected=expected,score=score,probs=ps,signed_belief=NAMES[signed(score)],
                  available=list(offered),falsifier="any different observed class" if expected else None)
        self.log.flush()
        f=self.alt(b,[m],q,"slot"+str(slot))
        inp=self.feats(q.frame,h)
        if m=="hand":
            policy.paid(f)
        else:
            policy.paid(inp,f)
        s2,p2=policy.view(q.frame,h,q.action,z)
        self.emit("answer",root=root,arm=m,slot=slot,edit=self.code(q),Z=z,Y=f.changed,
                  actual=NAMES[kind(f.changed,z)],relation=relation(f.changed,z),steps=f.steps,
                  prediction_falsified=expected!=NAMES[kind(f.changed,z)] if expected else None,
                  old_score=score,new_score=s2,old_probs=ps,new_probs=p2)
        self.memo[m].append(self.mem(f,expected))
        return q
    def study(self):
        self.emit("source",life=self.i,seed=self.seed,actual_incumbent=self.token,source=self.parent,
                  depth=self.d,world=self.world,banks=self.banks,prior_counts=[len(self.hand.facts),len(self.hand.owns),
                           len(self.hand.families),len(self.hand.singles)])
        nats,paired=[],[]
        warm_samples=[]
        for r in self.banks["warm"]:
            b,points=self.base(r,ARMS,"warm_current")
            if not points: continue
            zz=b["result"]
            nats.append([(self.feats(f,points[:j]),zz) for j,f in enumerate(points)])
            # Unconditional coverage; neither case success nor dynamics decide this choice.
            take=self.rng.sample(self.menu(points),2)
            self.emit("warm_assigned",root=r,edits=[self.code(q) for q,h in take])
            self.hand.natural(points,zz)
            rows=[]
            for q,h in take:
                f=self.alt(b,ARMS,q,"warm_paid")
                rows.append((self.feats(q.frame,h),f))
                self.hand.paid(f)
                warm_samples.append(self.mem(f,None))
            paired.append(rows)
        hp=C["fit"]
        torch.manual_seed(hp["seed"]+self.i)
        encoder=SeqPolicy(self.feats,GRU(hp["hidden"]),hp["online_sgd_lr"])
        initial=encoder.weights()
        encoder.fit(nats,paired,hp["initial_adam_steps"],hp["initial_lr"],self.seed)
        models={"hand":self.hand,"gru":encoder,"gru_qwen":encoder.snapshot()}
        before={m:p.snapshot() for m,p in models.items()}
        for m in ARMS: self.memo[m]=warm_samples[-5:].copy()
        self.emit("trained",n_params=sum(p.numel() for p in encoder.net.parameters()),init=initial,
                  warm=encoder.weights(),same_start=encoder.weights()==models["gru_qwen"].weights(),
                  initial_steps=encoder.updates,natural_roots=len(nats),paired_roots=len(paired),
                  paired_count=sum(map(len,paired)))
        torch.save(encoder.net.state_dict(),OUT/f"{self.i}_warm.pt")
        for root,witness in zip(self.banks["development"],self.banks["witness"],strict=True):
            b,points=self.base(root,ARMS,"dev_current")
            z=b["result"]
            features=[self.feats(f,points[:j]) for j,f in enumerate(points)]
            for m,policy in models.items():
                if m=="hand": policy.natural(points,z)
                else: policy.natural(features,z)
            if not points or z==3:
                self.emit("ordinary_only",root=root,Z=z,sites=len(points)); continue
            for m,policy in models.items():
                menu=self.menu(points)
                q1=self.acquisition(m,root,b,points,menu,policy,1)
                unseen=[(q,h) for q,h in menu if q!=q1]
                pre=policy.snapshot()
                q2=self.acquisition(m,root,b,points,unseen,policy,2)
                for tag,model in (("before_receipt",pre),("after_receipt",policy)):
                    self.execute_policy(witness,m,model,tag)
                self.emit("witness",source_root=root,root=witness,arm=m,edit=self.code(q2) if q2 else None)
        for m,p in models.items():
            if m!="hand":
                torch.save(p.net.state_dict(),OUT/f"{self.i}_{m}.pt")
                self.emit("fitted",arm=m,final=p.weights(),steps=p.updates)
        panel={m:{"current":[],"draft":[]} for m in ARMS}
        cost={m:Counter() for m in ARMS}
        for r in self.banks["panel"]:
            x=self.journey(r,ARMS,"panel_current")
            for m,p in models.items():
                y=self.execute_policy(r,m,p,"panel_draft")
                panel[m]["current"].append(x["result"]); panel[m]["draft"].append(y["result"])
                cost[m].update({"current":len(x["trace"]),"draft":len(y["trace"])})
        adopted={}
        for m in ARMS:
            decision=v.select({k:tuple(a) for k,a in panel[m].items()},dict(cost[m]),("draft","current"))
            adopted[m]=decision["role"]
            self.emit("adopt",arm=m,decision=decision)
        for r in self.banks["held"]:
            self.journey(r,ARMS,"held_current")
            for m,p in models.items():
                for role,which in (("held_warm",before[m]),("held_draft",p),("held_installed",p if adopted[m]=="draft" else None)):
                    self.execute_policy(r,m,which,role)
        for m in ARMS:
            assert self.count[m+"_episodes"]<=C["limits"]["max_new_logical_episodes_per_arm_per_life"]
        self.emit("closed",counts=self.count)
        return dict(life=self.i,seed=self.seed,source=self.parent,adopted=adopted,counts=self.count)

def main():
    OUT.mkdir()
    qwen=identity()
    paths=[Path(__file__),HERE/"source.py",HERE/"qwen_local.py",HERE/"contract.json",HERE/"MODEL.md",
           REPO/"src/rfl_feedback_training_v331/__init__.py"]
    record(OUT/"start.json",dict(utc=stamp(),contract=C,inputs={str(p.relative_to(REPO)):v.digest(p) for p in paths},
                                 qwen=qwen,python=sys.version,torch=torch.__version__))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    done=[]; start=time.perf_counter()
    try:
        jobs=all_jobs()
        for i in C["source_indices"]:
            run=Life(i,jobs[i])
            with gzip.open(OUT/f"life{i}.jsonl.gz","xt",encoding="utf8",compresslevel=3) as log:
                run.log=log
                row=run.study()
            record(OUT/f"life{i}.json",row); done.append(row)
            print(f"life {i} sealed, {row['counts']['physical_episodes']} paths, {run.count['physical_steps']} steps",flush=True)
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        record(OUT/"exit.json",dict(utc=stamp(),complete=len(done)==len(C["source_indices"]),
                                    finished=len(done),elapsed=time.perf_counter()-start))
if __name__=="__main__": main()

