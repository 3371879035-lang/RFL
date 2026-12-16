"""Prospective questioning and whole-policy adoption; all answers come from complete tasks."""
import gzip,json,sys,time,traceback
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];P334=HERE.parent/"paired_timing_v334"
sys.path.insert(0,str(P334))
import run334 as old
from rfl_practice_or_adopt_v335 import Geometry,Memory,Decision,extend,pooled_prior
import numpy as np
import torch
v,read,save,utc=old.v,old.read,old.save,old.utc
C=read(HERE/"contract.json");O=HERE/"run1"
ARMS=("uniform","greedy","info");ELIG=("history",*ARMS,"value","online")
FULL=("base","incumbent","hold","wait","coupled",*ELIG)

def archives():
    result=[]
    for i in C["lives"]:
        with np.load(P334/"run1"/f"{i}_timing.npz") as z:wt=z["context"]
        X=[];code=[];roots=[];ws=[];buf=defaultdict(dict);n=0
        with gzip.open(P334/"run1"/f"{i}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                q=json.loads(line);event=q["event"]
                if event=="checkpoint" and q["k"]==96:break
                if q.get("phase")!="train":continue
                r=q["root"]
                if event=="offer":buf[r][q["t"]]=q
                if event=="book":
                    survival=1.;n+=1
                    for t,y in zip(q["early_t"],q["Y"],strict=True):
                        a=buf[r][t];phi=np.asarray(a["phi"]);v0=1./(1+np.exp(-phi@wt));w=survival*v0;survival*=1-v0
                        X.append(extend(phi,q["mode"],a["old_score"]));code.append(q["Z"]*16+q["old_y"]*4+y);ws.append(w);roots.append(r)
        assert n==96
        result.append(tuple(map(np.asarray,(X,code,ws,roots))))
    return result

class Paused(v.Episode):
    def __init__(self,*a):super().__init__(*a);self.pending=None
    def prime(self):self.pending=super().inspect()
    def inspect(self):
        if self.pending is None:return super().inspect()
        ret=self.pending;self.pending=None;return ret

class Experiment(old.Experiment):
    def __init__(self,i,arch):
        super().__init__(i)
        self.seed=C["seed_start"]+i;p=read(P334/"run1"/f"{i}.json")
        assert p["kept"]["context"]=="current" and p["inc"]==self.line
        self.online.net.load_state_dict(torch.load(P334/"run1"/f"{i}_online.pt",map_location="cpu",weights_only=True))
        self.online.cache.clear();self.online.updates=0;assert self.online.weights()==p["online"]
        with np.load(P334/"run1"/f"{i}_timing.npz") as z:self.heads["context"].w=z["context"]
        data=arch[i];self.geom=Geometry(data,pooled_prior(arch,i))
        self.models={m:Memory(self.geom,data) for m in ("history",*ARMS)}
        self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world)
        self.bank={};self.modes={}
        for j,(k,(off,n)) in enumerate(C["banks"].items()):
            gr=[self.arena.allocate(off+z*C["stride"],n,zone) for z,zone in enumerate(C["zones"])]
            rs=[gr[z][l] for l in range(n) for z in range(3)];self.bank[k]=rs
            if k!="extra":self.modes.update(zip(rs,old.prev.slots(self.seed*53+137*j,len(rs)),strict=True))
        self.bill={m:Counter() for m in (*ARMS,"online")};self.orig=data
    def newdec(self,r,m):
        return Decision(self.prior,self.modes[r],self.seed,self.heads["context"],m,self.models)
    def perform(self,r,m,phase,tag="policy",k=None,charge=(),return_dec=False):
        if m=="base":return self.reference(r,phase,m,tag,k,charge)
        if m=="incumbent":return self.incumbent(r,phase,m,tag,k)
        if m=="online":return self.policy(r,m,self.online,phase,tag,k=k,charge=charge)
        dec=self.newdec(r,m)
        row=self.policy(r,m,dec,phase,tag,k=k,charge=charge)
        self.emit("choice",root=r,phase=phase,tag=tag,k=k,arm=m,mode=self.modes[r],offer=dec.offer,pick=dec.pick)
        return (row,dec) if return_dec else row
    def pause(self,r):
        dec=self.newdec(r,"scout")
        ep=Paused(self.arena.specs[r],r,self.ps,self.plan.add(v.Layer("readout",dec)),self.act)
        while ep.live:
            ep.prime()
            if dec.closed:break
            ep.step()
        if dec.offer:assert ep.pending is not None and len(ep.trace)==dec.offer["t"]
        return ep,dec
    def original(self,r,ep,k):
        done=ep.finish()
        row=dict(case=r,role="base",route=ep.drive.route,fork=ep.drive.fork,**asdict(done))
        n=len(row["trace"]);self.count.update(episodes=1,steps=n)
        for m in ARMS:self.bill[m].update(episodes=1,steps=n)
        self.emit("path",root=r,phase="train",k=k,tag="base",arm="shared",charged=ARMS,Z=row["result"],trace=row["trace"],
                  seen=[(t,a) for t,l in enumerate(row["route"]) for ix,a in l["seen"] if ix==self.depth],judgments=[])
        return row
    def block(self,k,rs):
        pre={r:self.pause(r) for r in rs};nom={r:d for r,(ep,d) in pre.items() if d.offer}
        order=list(nom);Random(self.seed*397+k).shuffle(order)
        scores={m:{r:self.models[m].assess(nom[r].offer["x"]) for r in order} for m in ARMS}
        quota=min(len(order),3)
        selected={"uniform":order[:quota],"greedy":sorted(order,key=lambda r:-scores["greedy"][r]["margin"])[:quota],
                  "info":sorted(order,key=lambda r:-scores["info"][r]["info"])[:quota]}
        self.emit("request",k=k,roots=rs,nom={r:dict(offer=d.offer,steps_so_far=len(pre[r][0].trace)) for r,d in nom.items()},
                  priority=order,scores=scores,chosen=selected)
        baseline={r:self.original(r,ep,k) for r,(ep,_) in pre.items()}
        updates={m:[] for m in ARMS}
        for r,d in nom.items():
            charged=[m for m in ARMS if r in selected[m]]
            if not charged:continue
            base=baseline[r];vals=[base["result"]]
            for m in ("wait","coupled"):
                row,dec=self.perform(r,m,"train",k=k,charge=charged,return_dec=True)
                assert (dec.offer["t"],dec.offer["A"])==(d.offer["t"],d.offer["A"])
                if m=="coupled":v.observed(v.Question(d.frame,d.A),base,row)
                if dec.pick is None:assert row["trace"]==base["trace"]
                vals.append(row["result"])
            code=16*vals[0]+4*vals[1]+vals[2]
            for m in charged:updates[m].append((d.offer["x"],code))
            self.emit("answer",k=k,root=r,t=d.offer["t"],triple=vals,charged=charged)
        for m in ARMS:self.models[m].add(updates[m])
        n=len(rs)+2*quota;assert n%2==0
        for r in rs[:n//2]:self.ordinary(r,baseline[r],k)
        assert len({b["episodes"] for b in self.bill.values()})==1
        self.emit("update",k=k,sizes={m:len(mem.c) for m,mem in self.models.items()},bill=old.names(self.bill))
    def curve(self,k):
        for r in self.bank["curve"]:
            for m in (*ARMS,"value","online"):self.perform(r,m,"curve",k=k)
        self.emit("checkpoint",k=k,bill=old.names(self.bill))
    def study(self):
        self.emit("origin",i=self.i,seed=self.seed,world=self.world,banks=self.bank,modes=self.modes,
                  source=self.parent,token=self.token,inc=self.line,online=self.online.weights(),prior=self.prior.weights(),
                  old_rows=len(self.orig[1]),old_weight=float(sum(self.orig[2])),gamma=self.geom.gamma.tolist(),
                  calibration_before=self.geom.before,calibration_after=self.geom.after)
        self.curve(0)
        for k in range(1,9):
            self.block(k,self.bank["train"][(k-1)*24:k*24])
            if k%2==0:self.curve(k)
        results={m:dict(current=[],draft=[]) for m in ELIG};cost={m:Counter() for m in ELIG}
        for r in self.bank["panel"]:
            inc=self.perform(r,"incumbent","panel")
            for m in ELIG:
                rr=self.perform(r,m,"panel");results[m]["current"].append(inc["result"]);results[m]["draft"].append(rr["result"])
                cost[m].update(current=len(inc["trace"]),draft=len(rr["trace"]))
        chosen={}
        for m in ELIG:
            verdict=v.select({j:tuple(l) for j,l in results[m].items()},dict(cost[m]),("draft","current"))
            chosen[m]=verdict["role"];self.emit("retain",arm=m,decision=verdict)
        for r in self.bank["held"]:
            rows={m:self.perform(r,m,"held") for m in FULL}
            for m in ELIG:
                if chosen[m]=="draft":z=self.perform(r,m,"held","installed")
                else:z=self.incumbent(r,"held",m,"installed")
                assert z["trace"]==rows[m if chosen[m]=="draft" else "incumbent"]["trace"]
        ck=dict(center=self.geom.center,scale=self.geom.std,gamma=self.geom.gamma,prior=self.geom.prior)
        for m,mem in self.models.items():
            ck[m+"_X"]=mem.X;ck[m+"_c"]=mem.c;ck[m+"_w"]=mem.w
        np.savez_compressed(O/f"{self.i}_memory.npz",**ck);torch.save(self.online.net.state_dict(),O/f"{self.i}_online.pt")
        out=dict(i=self.i,counts=self.count,bill=self.bill,kept=chosen,line=self.line,online=self.online.weights(),ordinary_steps=self.online.updates)
        self.emit("end",**out);return out
def work(i,arch):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(O/f"{i}.jsonl.gz","xt",encoding="utf8",compresslevel=2) as f:
            e=Experiment(i,arch);e.log=f;out=e.study()
        save(O/f"{i}.json",out);return i
    except Exception:
        (O/f"{i}_failure.txt").write_text(traceback.format_exc(),encoding="utf8");raise
def main():
    O.mkdir();assert read(P334/"run1/exit.json")["complete"]
    bindings=[Path(__file__),HERE/"contract.json",HERE/"MODEL.md",REPO/"src/rfl_practice_or_adopt_v335/__init__.py",
              REPO/"src/rfl_paired_timing_v334/__init__.py",P334/"run334.py",P334/"run1/exit.json",P334/"run1/start.json",
              *(P334/"run1"/(str(i)+s) for i in C["lives"] for s in (".json",".jsonl.gz","_timing.npz","_online.pt"))]
    pins={p.relative_to(REPO).as_posix():v.digest(p) for p in bindings}
    save(O/"start.json",dict(utc=utc(),inputs=pins,contract=C,python=sys.version,torch=torch.__version__))
    t=time.monotonic();ok=False
    try:
        a=archives()
        with ProcessPoolExecutor(max_workers=C["parallel_lives"]) as pool:
            for i in pool.map(work,C["lives"],[a]*len(C["lives"])):print("finished",i,flush=True)
        ok=True
    finally:
        lives=[i for i in C["lives"] if (O/f"{i}.json").exists()];counts=Counter()
        for i in lives:counts.update(read(O/f"{i}.json")["counts"])
        complete=ok and len(lives)==8 and counts["episodes"]<=C["limits"]["physical_rollouts"] and counts["steps"]<=C["limits"]["physical_steps"]
        save(O/"exit.json",dict(utc=utc(),complete=complete,completed=lives,counts=counts,seconds=time.monotonic()-t))
        if ok:assert complete
if __name__=="__main__":main()
