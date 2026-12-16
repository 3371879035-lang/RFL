"""Same prospective trial, same updates, different resolution of genuine feedback."""
import sys,time,json,gzip,hashlib,traceback
from pathlib import Path
from collections import Counter
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from random import Random
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];P336=HERE.parent/"reopen_default_v336";FOLLOW=P336/"forecast_followup"
sys.path.insert(0,str(FOLLOW))
import run_followup as prior
p=prior.parent;old=p.old;v,read,save,utc=p.v,p.read,p.save,p.utc
from rfl_practice_or_adopt_v335 import Decision
from rfl_reopen_default_v336 import Reopen,FrozenEarly
from rfl_path_feedback_v337 import MODES,Hazard,Policy,first_losses,data,subset,combined,step
import numpy as np
import torch
C=read(HERE/"contract.json");R=HERE/"run1";T=P336/"run1";F=FOLLOW/"run1";G="online"
def netsha(n):
    h=hashlib.sha256()
    for x in n.state_dict().values():h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def archived():
    rows=[dict(stage=334,i=q["i"],r=q["r"],x=q["x"],actions=[q["b"],q["o"]],ys=[q["K"],q["O"]]) for q in read(T/"historic_pairs.json")]
    assert len(rows)==603
    for i in C["sources"]:
        q0=len(rows);paths={};req=None
        with gzip.open(T/f"{i}.jsonl.gz","rt",encoding="utf8") as f:
            for line in f:
                q=json.loads(line);ev=q["event"]
                if ev=="request":req=q;paths={}
                if ev=="path" and q["phase"]=="practice":paths[q["root"],q["arm"]]=q
                if ev=="answer" and "active" in q["buyers"]:
                    r=q["root"];s=req["sites"][str(r)]["site"];assert r in req["bought"]["active"]
                    bound=[paths[r,k] for k in ("shared","closed","alt")]
                    assert q["KON"]==[rec["Z"] for rec in bound]
                    for j,rec in enumerate(bound):
                        t=s["t"];assert rec["trace"][:t]==bound[0]["trace"][:t] and rec["trace"][t]["at"]["action"]==s["actions"][j]
                    rows.append(dict(stage=336,i=i,r=r,x=s["x"],actions=s["actions"],ys=q["KON"]))
                if ev=="update" and q["k"]==8:break
        assert len(rows)-q0==48
    assert len({(r["stage"],r["i"],r["r"]) for r in rows})==len(rows)
    return rows
def warm(hist):
    c=C["warm"];torch.manual_seed(c["seed"]);rg=np.random.default_rng(c["seed"])
    X=np.array([r["x"] for r in hist]);sd=X.std(0);mu=X.mean(0);scale=np.where(sd>1.e-9,sd,1.)
    net=Hazard(mu,scale);init=netsha(net);op=torch.optim.AdamW(net.parameters(),lr=c["lr"],weight_decay=C["practice"]["weight_decay"])
    ds=data(hist,"end");loss=[]
    for j in range(c["steps"]):
        ix=rg.integers(len(hist),size=c["batch"]);loss.append(step(net,op,subset(ds,ix)))
    torch.save(net.state_dict(),R/"warm.pt");np.savez(R/"scale.npz",center=mu,scale=scale)
    save(R/"warm.json",dict(initial=init,final=netsha(net),params=sum(x.numel() for x in net.parameters()),loss=loss,
                             train_rows=len(hist),old_own={i:sum(r["i"]==i for r in hist) for i in C["sources"]}))
class StoredCalibration(prior.Calibrator):
    def __init__(self,head,i):
        z=read(F/f"{i}_fit.json")["calibrators"]["conditional"];self.head=head;self.kind="conditional"
        self.w={int(j):np.array(b) for j,b in z["w"].items()};self.scales={int(j):np.array(b) for j,b in z["scale"].items()}
class Experiment(old.Experiment):
    pause=p.Experiment.pause
    def __init__(self,i,hist):
        super().__init__(i);self.seed=C["seed"]+i
        q=read(T/f"{i}.json");f=read(F/f"{i}.json");assert f["previous"]==q["kept"]["active"]
        self.inst="calibrated" if f["kept"]=="draft" else "v336" if f["previous"]=="draft" else "prior"
        self.online.net.load_state_dict(torch.load(T/f"{i}_online.pt",weights_only=True,map_location="cpu"))
        self.online.updates=0;self.online.cache.clear();assert self.online.weights()==q["online"]
        with np.load(T/f"{i}_head.npz") as z:self.v336=prior.Head(dict(z.items()))
        with np.load(p.P334/"run1"/f"{i}_timing.npz") as z:self.heads["context"].w=z["context"]
        with np.load(p.P335/"run1"/f"{i}_memory.npz") as z:self.early=FrozenEarly(z)
        s=read(R/"warm.json")["final"];pack=torch.load(R/"warm.pt",weights_only=True,map_location="cpu")
        self.nets={};self.optim={};self.models={"v336":self.v336}
        if self.inst=="calibrated":self.models["calibrated"]=StoredCalibration(self.v336,i)
        with np.load(R/"scale.npz") as z:mu,sd=z["center"],z["scale"]
        cfg=C["practice"]
        for m in MODES:
            n=Hazard(mu,sd);n.load_state_dict(pack);assert netsha(n)==s
            self.nets[m]=n;self.models[m]=Policy(n);self.optim[m]=torch.optim.AdamW(n.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
        self.own=[j for j,r in enumerate(hist) if r["i"]==i];self.old_data=data([hist[j] for j in self.own],"end");self.fresh=[]
        self.bill={m:Counter() for m in (*MODES,G)};self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world);self.bank={};self.modes={}
        for j,(k,(off,n)) in enumerate(C["banks"].items()):
            groups=[self.arena.allocate(off+C["stride"]*l,n,z) for l,z in enumerate(C["zones"])]
            rs=[groups[l][b] for b in range(n) for l in range(3)];self.bank[k]=rs
            self.modes.update(zip(rs,old.prev.slots(self.seed*53+137*j,len(rs)),strict=True))
    def dec(self,r,m):
        inner=Decision(self.prior,self.modes[r],self.seed,self.heads["context"],"info",{"info":self.early})
        return Reopen(inner,m,self.models)
    def run(self,r,m,phase,tag="policy",k=None,charge=(),give=False,label=None):
        arm=m if label is None else label
        if m=="base":return self.reference(r,phase,arm,tag,k,charge)
        if m=="incumbent":
            if self.inst=="prior":return self.incumbent(r,phase,arm,tag,k)
            m=self.inst
        if m==G:return self.policy(r,arm,self.online,phase,tag,k=k,charge=charge)
        d=self.dec(r,m);q=self.policy(r,arm,d,phase,tag,k=k,charge=charge)
        self.emit("choice",root=r,phase=phase,k=k,tag=tag,arm=arm,model=m,site=d.site,pick=d.inner.pick)
        return (q,d) if give else q
    def resume(self,r,ep,k):
        done=ep.finish();row=dict(case=r,role="K",route=ep.drive.route,fork=ep.drive.fork,**asdict(done));n=len(row["trace"])
        self.count.update(episodes=1,steps=n)
        for m in MODES:self.bill[m].update(episodes=1,steps=n)
        self.emit("path",phase="practice",root=r,k=k,arm="shared",tag="K",charged=MODES,Z=row["result"],trace=row["trace"])
        return row
    def block(self,k,rs):
        cfg=C["practice"];paused={r:self.pause(r) for r in rs};avail={r:d.site for r,(ep,d) in paused.items() if d.site}
        order=list(avail);Random(self.seed*383+k).shuffle(order);rr=order[:cfg["quota"]]
        preds={r:{m:self.models[m].choose(avail[r]["x"],avail[r]["actions"]) for m in MODES} for r in rr}
        self.emit("request",k=k,roots=rs,offered={r:[s["t"],len(paused[r][0].trace)] for r,s in avail.items()},bought=rr,
                  sites={r:avail[r] for r in rr},prospective=preds)
        base={r:self.resume(r,ep,k) for r,(ep,d) in paused.items()}
        for r in rr:
            s=avail[r];t=s["t"];br=[base[r]]
            for j,m in enumerate(("closed","alt"),1):
                q,d=self.run(r,m,"practice",k=k,charge=MODES,give=True)
                assert (d.site["t"],d.site["actions"],d.site["x"])==(t,s["actions"],s["x"])
                v.observed(v.Question(d.frame,s["actions"][j]),br[0],q);br.append(q)
            ys=[q["result"] for q in br];labels=[first_losses(q["trace"],t,q["result"]) for q in br]
            record=dict(r=r,x=s["x"],actions=s["actions"],ys=ys,times=[z[0] for z in labels],why=[z[1] for z in labels])
            self.emit("receipt",k=k,record=record);self.fresh.append(record)
        # Separate ordinary learner; do not use a withdrawn-clock scout as the original reference.
        n=len(rs)+2*len(rr)
        for r in rs[:n//2]:self.ordinary(r,None,k)
        assert len(set(b["episodes"] for b in self.bill.values()))==1
        recent={m:data(self.fresh,m) for m in MODES}
        gen=np.random.default_rng(self.seed*593+k);schedule=[];loss={m:[] for m in MODES}
        for j in range(cfg["steps_after_batch"]):
            a=gen.integers(len(self.own),size=cfg["old_per_step"]);b=gen.integers(len(self.fresh),size=cfg["new_per_step"])
            schedule.append(([self.own[l] for l in a],[self.fresh[l]["r"] for l in b]))
            od=subset(self.old_data,a)
            for m in MODES:loss[m].append(step(self.nets[m],self.optim[m],combined(od,subset(recent[m],b))))
        self.emit("update",k=k,bill=old.names(self.bill),schedule=schedule,loss=loss,hash={m:netsha(n) for m,n in self.nets.items()})
    def curve(self,k):
        for r in self.bank["curve"]:
            for m in (*MODES,G):self.run(r,m,"curve",k=k)
        self.emit("checkpoint",k=k,bill=old.names(self.bill))
    def study(self):
        self.emit("origin",i=self.i,seed=self.seed,source=self.parent,world=self.world,inst=self.inst,banks=self.bank,modes=self.modes,
                  warm={m:netsha(n) for m,n in self.nets.items()},online=self.online.weights(),archive_index=self.own)
        self.curve(0);cfg=C["practice"];w=cfg["roots_per_batch"]
        for k in range(1,cfg["batches"]+1):
            self.block(k,self.bank["train"][(k-1)*w:k*w])
            if k in C["checks"]:self.curve(k)
        verdicts={};vct={m:dict(current=[],draft=[]) for m in C["retention"]};cost={m:Counter() for m in vct}
        for r in self.bank["panel"]:
            inc=self.run(r,"incumbent","panel")
            for m in vct:
                q=self.run(r,m,"panel");vct[m]["current"].append(inc["result"]);vct[m]["draft"].append(q["result"])
                cost[m].update(current=len(inc["trace"]),draft=len(q["trace"]))
        for m in vct:
            verdict=v.select({s:tuple(w) for s,w in vct[m].items()},dict(cost[m]),("draft","current"))
            self.emit("retain",arm=m,verdict=verdict);verdicts[m]=verdict["role"]
        for r in self.bank["held"]:
            raw={m:self.run(r,m,"held") for m in C["arms"]}
            for m in verdicts:
                src=m if verdicts[m]=="draft" else "incumbent";q=self.run(r,src,"held","installed",label=m)
                assert raw[src]["trace"]==q["trace"]
        for m,n in self.nets.items():torch.save(n.state_dict(),R/f"{self.i}_{m}.pt")
        torch.save(self.online.net.state_dict(),R/f"{self.i}_online.pt")
        out=dict(i=self.i,counts=self.count,bill=self.bill,kept=verdicts,inc=self.inst,online=self.online.weights(),hash={m:netsha(n) for m,n in self.nets.items()})
        self.emit("end",**out);return out
def work(i,hist):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f"{i}.jsonl.gz","xt",encoding="utf8",compresslevel=2) as f:
            e=Experiment(i,hist);e.log=f;out=e.study()
        save(R/f"{i}.json",out);print("finished",i,flush=True)
    except Exception:
        (R/f"{i}_error.txt").write_text(traceback.format_exc(),encoding="utf8");raise
def main():
    R.mkdir();assert read(F/"exit.json")["complete"] and read(T/"exit.json")["complete"];torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    files=[Path(__file__),HERE/"contract.json",HERE/"MODEL.md",REPO/"src/rfl_path_feedback_v337/__init__.py",P336/"run336.py",FOLLOW/"run_followup.py",T/"historic_pairs.json",F/"exit.json",T/"exit.json",
           *(T/(str(i)+s) for i in C["sources"] for s in (".jsonl.gz",".json","_head.npz","_online.pt")),
           *(F/f"{i}.json" for i in C["sources"]),*(F/f"{i}_fit.json" for i in C["sources"] if read(F/f"{i}.json")["kept"]=="draft"),
           *(p.P335/"run1"/f"{i}_memory.npz" for i in C["sources"]),*(p.P334/"run1"/f"{i}_timing.npz" for i in C["sources"])]
    pins={q.relative_to(REPO).as_posix():v.digest(q) for q in files}
    save(R/"start.json",dict(utc=utc(),contract=C,inputs=pins,torch=torch.__version__,python=sys.version))
    t=time.monotonic();ok=False
    try:
        rows=archived();save(R/"archive.json",rows);warm(rows)
        with ProcessPoolExecutor(max_workers=C["budget"]["parallel"]) as pool:list(pool.map(work,C["sources"],[rows]*len(C["sources"])))
        ok=True
    finally:
        done=[i for i in C["sources"] if (R/f"{i}.json").exists()];counts=Counter()
        for i in done:counts.update(read(R/f"{i}.json")["counts"])
        complete=ok and len(done)==8 and counts["episodes"]<=C["budget"]["max_rollouts"] and counts["steps"]<=C["budget"]["max_steps"]
        save(R/"exit.json",dict(utc=utc(),complete=complete,done=done,counts=counts,seconds=time.monotonic()-t))
        if ok:assert complete
if __name__=="__main__":main()
