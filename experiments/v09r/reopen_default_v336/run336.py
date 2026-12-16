"""Paired, prospective default-action trials on new roots. Never load a held trace for learning."""
import sys,time,json,gzip,traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from dataclasses import asdict
from random import Random
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];P335=HERE.parent/"practice_or_adopt_v335"
sys.path.insert(0,str(P335))
import run335 as prior
from rfl_practice_or_adopt_v335 import Decision
from rfl_reopen_default_v336 import Basis,Contrast,Reopen,FrozenEarly,sensed
import torch
import numpy as np
old=prior.old;v,read,save,utc=prior.v,prior.read,prior.save,prior.utc
P334=prior.P334;C=read(HERE/"contract.json");O=HERE/"run1";LEARN=("uniform","active")
def historic():
    rows=[]
    for i in C["sources"]:
        slot={};base={};fixed={};books=0
        with gzip.open(P334/"run1"/f"{i}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                q=json.loads(line);ev=q["event"]
                if ev=="checkpoint" and q["k"]==96:break
                if q.get("phase")!="train":continue
                r=q["root"]
                if ev=="old_slot":slot[r]=q
                if ev=="path":
                    if q["tag"]=="base":base[r]=q
                    if q["tag"].startswith("fixed_"):fixed[r,int(q["tag"][6:])]=q
                if ev!="book":continue
                books+=1;t=q["old_t"];a=q["A"];b=q["old_base"]
                if t is None or a==b:continue
                raw,act=base[r],fixed[r,t];s=slot[r];p=raw["trace"];u=act["trace"]
                assert p[:t]==u[:t] and p[t]["at"]["action"]==b and u[t]["at"]["action"]==a
                assert p[t]["at"]["x"]==u[t]["at"]["x"]==s["visible"] and t>0 and [raw["Z"],act["Z"]]==[q["Z"],q["old_y"]]
                obs=v.site(r,t,s["visible"],b,p[t-1]);x=sensed(obs.current,obs.past)
                rows.append(dict(i=i,r=r,t=t,x=x.tolist(),b=b,o=a,K=raw["Z"],O=act["Z"]))
        assert books==96
    assert len({(q["i"],q["r"]) for q in rows})==len(rows)
    return rows
class Experiment(old.Experiment):
    def __init__(self,i,records):
        super().__init__(i);self.seed=C["seed"]+i
        p=read(P335/"run1"/f"{i}.json");assert p["kept"]["info"]=="current" and p["line"]==self.line
        self.online.net.load_state_dict(torch.load(P335/"run1"/f"{i}_online.pt",map_location="cpu",weights_only=True))
        self.online.cache.clear();self.online.updates=0;assert self.online.weights()==p["online"]
        with np.load(P334/"run1"/f"{i}_timing.npz") as weights:self.heads["context"].w=weights["context"]
        with np.load(P335/"run1"/f"{i}_memory.npz") as pack:self.early=FrozenEarly(pack)
        w=np.array([1. if q["i"]==i else 1/7 for q in records]);self.basis=Basis(records,w)
        self.hist=Contrast(self.basis,records,w)
        self.models={"archive":self.hist,**{m:self.hist.clone() for m in LEARN},"flat":Contrast(self.basis,records,w,False)}
        self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world)
        self.bank={};self.modes={}
        for j,(k,(off,n)) in enumerate(C["banks"].items()):
            gr=[self.arena.allocate(off+z*C["stride"],n,zone) for z,zone in enumerate(C["zones"])]
            rs=[gr[z][l] for l in range(n) for z in range(3)];self.bank[k]=rs
            self.modes.update(zip(rs,old.prev.slots(self.seed*53+137*j,len(rs)),strict=True))
        self.bill={m:Counter() for m in (*LEARN,"online")}
    def dec(self,r,m):
        inner=Decision(self.prior,self.modes[r],self.seed,self.heads["context"],"info",{"info":self.early})
        return Reopen(inner,m,self.models)
    def perform(self,r,m,phase,tag="policy",k=None,charge=(),give=False):
        if m=="base":return self.reference(r,phase,m,tag,k,charge)
        if m=="incumbent":return self.incumbent(r,phase,m,tag,k)
        if m=="online":return self.policy(r,m,self.online,phase,tag,k=k,charge=charge)
        dec=self.dec(r,m);rr=self.policy(r,m,dec,phase,tag,k=k,charge=charge)
        ee=dec.inner.offer
        self.emit("choice",root=r,arm=m,phase=phase,tag=tag,k=k,site=dec.site,early=None if ee is None else [ee["t"],ee["d"]],old_pick=dec.inner.pick)
        return (rr,dec) if give else rr
    def pause(self,r):
        d=self.dec(r,"scout");ep=prior.Paused(self.arena.specs[r],r,self.ps,self.plan.add(v.Layer("readout",d)),self.act)
        while ep.live:
            ep.prime()
            if d.terminal_window:break
            ep.step()
        if d.site:assert ep.pending is not None and len(ep.trace)==d.site["t"]
        return ep,d
    def resume(self,r,ep,k):
        done=ep.finish();row=dict(case=r,role="K",route=ep.drive.route,fork=ep.drive.fork,**asdict(done))
        n=len(row["trace"]);self.count.update(episodes=1,steps=n)
        for m in LEARN:self.bill[m].update(episodes=1,steps=n)
        self.emit("path",root=r,phase="practice",k=k,arm="shared",tag="K",charged=LEARN,Z=row["result"],trace=row["trace"])
        return row
    def block(self,k,rs):
        paused={r:self.pause(r) for r in rs};queries={r:d for r,(_,d) in paused.items() if d.site is not None}
        order=list(queries);Random(self.seed*409+k).shuffle(order);n=min(C["questions_per_batch"],len(order))
        values={r:self.models["active"].value(queries[r].site["x"],queries[r].site["actions"]) for r in order}
        bought={"uniform":order[:n],"active":sorted(order,key=lambda r:-values[r])[:n]}
        self.emit("request",k=k,roots=rs,sites={r:dict(site=d.site,steps_so_far=len(paused[r][0].trace)) for r,d in queries.items()},
                  order=order,values=values,bought=bought)
        base={r:self.resume(r,ep,k) for r,(ep,_) in paused.items()};updates={m:[] for m in LEARN}
        for r,dec in queries.items():
            buyers=[m for m in LEARN if r in bought[m]]
            if not buyers:continue
            y=[base[r]["result"]];q=dec.site
            for j,m in enumerate(("closed","alt"),1):
                rr,p=self.perform(r,m,"practice",k=k,charge=buyers,give=True)
                assert (p.site["t"],p.site["actions"],p.site["x"])==(q["t"],q["actions"],q["x"])
                paid=v.observed(v.Question(dec.frame,q["actions"][j]),base[r],rr)
                y.append(paid.changed)
            self.emit("answer",root=r,k=k,t=q["t"],actions=q["actions"],KON=y,buyers=buyers)
            for m in buyers:updates[m].append((q,y))
        for m in LEARN:self.models[m].add(updates[m])
        self.models["flat"].add(updates["active"])
        for r in rs[:(len(rs)+2*n)//2]:self.ordinary(r,None,k)
        assert len(set(b["episodes"] for b in self.bill.values()))==1
        self.emit("update",k=k,bill=old.names(self.bill),purchased={m:p.purchased for m,p in self.models.items()})
    def curve(self,k):
        for r in self.bank["curve"]:
            for m in ("active","uniform","binary","online"):self.perform(r,m,"curve",k=k)
        self.emit("checkpoint",k=k,bill=old.names(self.bill))
    def study(self):
        self.emit("origin",i=self.i,seed=self.seed,world=self.world,banks=self.bank,modes=self.modes,
                  source=self.parent,token=self.token,line=self.line,prior=self.prior.weights(),online_start=self.online.weights(),
                  sigma2=self.hist.noise)
        self.curve(0)
        for k in range(1,9):
            self.block(k,self.bank["train"][(k-1)*24:k*24])
            if k in C["checks"]:self.curve(k)
        Z={m:{"current":[],"draft":[]} for m in C["retention"]};cost={m:Counter() for m in Z}
        for r in self.bank["panel"]:
            inc=self.perform(r,"incumbent","panel")
            for m in Z:
                rr=self.perform(r,m,"panel");Z[m]["current"].append(inc["result"]);Z[m]["draft"].append(rr["result"])
                cost[m].update(current=len(inc["trace"]),draft=len(rr["trace"]))
        retained={}
        for m in Z:
            verdict=v.select({j:tuple(l) for j,l in Z[m].items()},dict(cost[m]),("draft","current"));retained[m]=verdict["role"]
            self.emit("retain",arm=m,verdict=verdict)
        for r in self.bank["held"]:
            raw={m:self.perform(r,m,"held") for m in C["arms"]}
            for m in retained:
                if retained[m]=="draft":rr=self.perform(r,m,"held","installed")
                else:rr=self.incumbent(r,"held",m,"installed")
                assert rr["trace"]==raw[m if retained[m]=="draft" else "incumbent"]["trace"]
        np.savez_compressed(O/f"{self.i}_head.npz",**{m:p.w for m,p in self.models.items()},
                            center=self.basis.center,scale=self.basis.scale,nodes=self.basis.nodes,width=self.basis.width)
        torch.save(self.online.net.state_dict(),O/f"{self.i}_online.pt")
        out=dict(i=self.i,counts=self.count,bill=self.bill,kept=retained,cohort=self.line,online=self.online.weights(),online_updates=self.online.updates)
        self.emit("end",**out);return out
def work(i,records):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(O/f"{i}.jsonl.gz","xt",encoding="utf8",compresslevel=2) as f:
            a=Experiment(i,records);a.log=f;z=a.study()
        save(O/f"{i}.json",z);print("done",i,flush=True)
    except Exception:
        (O/f"{i}_error.txt").write_text(traceback.format_exc(),encoding="utf8");raise
def main():
    O.mkdir();assert read(P335/"run1/exit.json")["complete"]
    files=[HERE/"contract.json",HERE/"MODEL.md",Path(__file__),REPO/"src/rfl_reopen_default_v336/__init__.py",P335/"run335.py",P335/"run1/exit.json",P334/"run334.py",
           REPO/"src/rfl_practice_or_adopt_v335/__init__.py",*(P335/"run1"/(str(i)+f) for i in C["sources"] for f in (".json","_memory.npz","_online.pt")),
           *(P334/"run1"/(str(i)+f) for i in C["sources"] for f in (".jsonl.gz","_timing.npz"))]
    pins={p.relative_to(REPO).as_posix():v.digest(p) for p in files}
    save(O/"start.json",dict(utc=utc(),python=sys.version,torch=torch.__version__,inputs=pins,contract=C))
    t=time.monotonic();ok=False
    try:
        records=historic();save(O/"historic_pairs.json",records)
        with ProcessPoolExecutor(max_workers=C["parallel"]) as ex:list(ex.map(work,C["sources"],[records]*len(C["sources"])))
        ok=True
    finally:
        done=[i for i in C["sources"] if (O/f"{i}.json").exists()];tot=Counter()
        for i in done:tot.update(read(O/f"{i}.json")["counts"])
        complete=ok and len(done)==8 and tot["episodes"]<=C["bounds"]["rollouts"] and tot["steps"]<=C["bounds"]["steps"]
        save(O/"exit.json",dict(utc=utc(),complete=complete,completed=done,counts=tot,seconds=time.monotonic()-t))
        if ok:assert complete
if __name__=="__main__":main()
