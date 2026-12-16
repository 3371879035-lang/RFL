"""Independent continuing lineages. Timed actions proposed prospectively; all costed answers real."""
import json,gzip,sys,time,traceback
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[2];P333=HERE.parent/"matched_applicability_v333"
sys.path.insert(0,str(P333))
import run333 as prev
from rfl_paired_timing_v334 import Timing,TimedPlan,Case
from rfl_feedback_training_v331 import GRU,Features,SeqPolicy
from rfl_matched_applicability_v333 import Reader,Proposals
from rfl_prospective_execution_v332 import OnDecision
import numpy as np
import torch
v=prev.v;read=prev.read;save=prev.save;utc=prev.utc
O=HERE/"run1";C=read(HERE/"contract.json");G="online";CLOCK="clock";CTX="context";L=(CLOCK,CTX);A=(G,*L)
T=("old","first","neutral",CLOCK,CTX,"local_old")
def signed(y,z):return 0 if y==z else -1 if z&~y else 1
def names(b):return {m:dict(x) for m,x in b.items()}
def genbanks(arena):
    result={}
    for k,(off,n) in C["banks"].items():
        groups=[list(arena.allocate(off+z*1000,n,zone)) for z,zone in enumerate(C["zones"])]
        result[k]=[groups[z][j] for j in range(n) for z in range(3)]
    roots=sum(result.values(),[]);assert len(roots)==len(set(roots))
    return result

class Experiment(prev.old.Experiment):
    def __init__(self,i):
        self.i=i;self.seed=C["seed_start"]+i
        self.ps,self.plan,self.token,self.act,hand,self.parent=prev.restore(prev.all_jobs()[i])
        self.depth=len(self.plan.layers);s=read(P333/"run1"/f"{i}.json")
        self.features=Features(hand.snapshot().book)
        def neural(path,sha):
            n=GRU(32);n.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            p=SeqPolicy(self.features,n,.035);assert p.weights()==sha
            return p
        self.prior=neural(prev.P332/"run1"/f"{i}_live_all.pt",s["ref_sha"])
        self.online=neural(P333/"run1"/f"{i}_online.pt",s["online_end"])
        if s["kept"]["triad_context"]=="draft":
            self.inc=Reader(Proposals(self.prior),True)
            with np.load(P333/"run1"/f"{i}_triad_context.npz") as n:self.inc.w=n["w"]
            self.line="v333_context"
        elif s["previous"]=="draft":self.inc=self.prior;self.line="v332_live_all"
        else:self.inc=None;self.line="v329_original"
        self.heads={m:Timing(m==CTX) for m in L};self.cases=[];self.extra=0
        self.arena=v.ChangingArena(self.seed);self.world=("ordinary","thermal_change")[i%2];self.arena.set_world(self.world)
        self.bank=genbanks(self.arena);self.modes={r:m for j,(b,rows) in enumerate(self.bank.items()) if b!="extra" for r,m in
              zip(rows,prev.slots(self.seed*53+137*j,len(rows)),strict=True)}
        self.bill={m:Counter() for m in A};self.count=Counter();self.seq=0
    def reference(self,r,phase,role="shared",tag="base",k=None,charge=()):
        return self.runplan(r,self.plan.add(v.Layer("scan")),phase,tag,role,k=k,charge=charge)
    def incumbent(self,r,phase,role="incumbent",tag="policy",k=None):
        if self.inc is None:return self.reference(r,phase,role,tag,k)
        return self.policy(r,role,self.inc,phase,tag,k=k)
    def timed(self,r,role,phase,tag="policy",k=None,as_role=None):
        p=TimedPlan(self.prior,self.modes[r],role,self.seed,self.heads)
        m=role if as_role is None else as_role
        rr=self.policy(r,m,p,phase,tag,k=k)
        self.emit("pick",phase=phase,root=r,k=k,arm=m,role=role,tag=tag,A=p.A,pick=p.pick)
        return rr,p.pick
    def natural(self,r,m,ph,tag="policy",k=None):
        if m==G:return self.policy(r,m,self.online,ph,tag,k=k)
        return self.timed(r,m,ph,tag,k)[0]
    def book(self,r,ph,k=None,rans=None):
        training=ph=="train";charge=L if training else ()
        def notify(name,**data):self.emit(name,root=r,phase=ph,k=k,**data)
        scan=TimedPlan(self.prior,self.modes[r],"scan",self.seed,self.heads,notify)
        base=self.runplan(r,self.plan.add(v.Layer("readout",scan)),ph,"base","shared",k=k,charge=charge)
        z=base["result"];purchased={};bindings={}
        def buy(f,a):
            t=f.now.tick;q=v.Question(f,a);key=(t,a)
            assert key not in purchased and a!=f.now.action
            if rans is not None and key in rans:
                role,rr=rans[key];binding=("policy",role)
            else:
                rr=self.runplan(r,self.plan.add(v.Layer("fixed",at=t,action=a)),ph,"fixed_"+str(t),"shared",k=k,charge=charge)
                binding=("fixed",t)
            fc=v.observed(q,base,rr)
            purchased[key]=fc.changed;bindings[t]=binding
            return fc.changed
        old_y=z;ot=None;old_b=None
        if scan.old is not None:
            f,a=scan.old;ot=f.now.tick;old_b=f.now.action
            if a!=old_b:old_y=buy(f,a)
        ys=[buy(f,a) for f,a,phi in scan.early]
        ts=[f.now.tick for f,a,phi in scan.early]
        X=np.asarray([phi for f,a,phi in scan.early],dtype=float).reshape(-1,34)
        self.emit("book",phase=ph,root=r,k=k,A=scan.A,mode=self.modes[r],Z=z,old_t=ot,old_base=old_b,old_y=old_y,
                  early_t=ts,Y=ys,bindings=bindings)
        if training:self.cases.append(Case(X,np.asarray([signed(y,z) for y in ys]),signed(old_y,z)))
        return base
    def next_extra(self):
        r=self.bank["extra"][self.extra];self.extra+=1;return r
    def ordinary(self,r,base,k,only=False):
        ix=None
        if not only:
            def hit(s,_):
                self.emit("ordinary_commit",root=r,k=k,t=s.question.frame.now.tick,b=s.question.frame.now.action,a=s.question.action)
            live=OnDecision(self.online,hit)
            rr=self.policy(r,G,live,"ordinary","trial",k=k,charge=(G,));ix=live.issued
        if base is None:base=self.reference(r,"ordinary",k=k,charge=(G,))
        else:
            n=len(base["trace"]);self.bill[G].update(episodes=1,steps=n)
            self.emit("credit",root=r,k=k,arm=G,source="train/base",steps=n)
        if ix is not None:
            fact=v.observed(ix.question,base,rr)
            self.online.paid(self.features(ix.question.frame,ix.history),fact)
        elif not only:assert base["trace"]==rr["trace"]
        frames=v.frames(base,self.depth)
        self.online.natural([self.features(f,frames[:j]) for j,f in enumerate(frames)],base["result"])
        self.emit("ordinary_feedback",root=r,k=k,only=only,paired=ix is not None,natural=bool(frames),Z=base["result"])
    def curve(self,k):
        for r in self.bank["curve"]:
            if k==0:
                for m in ("old","first","neutral"):self.timed(r,m,"curve",k=k)
                self.incumbent(r,"curve",k=k)
            for m in A:self.natural(r,m,"curve",k=k)
        self.emit("checkpoint",k=k,bill=names(self.bill),weights={m:p.w.tolist() for m,p in self.heads.items()})
    def practice_block(self,k,roots):
        prior_n=self.bill[CTX]["episodes"]
        bas={r:self.book(r,"train",k) for r in roots}
        n=self.bill[CTX]["episodes"]-prior_n
        common=list(roots[:n//2])
        for r in common:self.ordinary(r,bas[r],k)
        for j in range(n//2-len(common)):self.ordinary(self.next_extra(),None,k)
        if n%2:self.ordinary(self.next_extra(),None,k,only=True)
        assert self.bill[G]["episodes"]==self.bill[CTX]["episodes"]==self.bill[CLOCK]["episodes"]
        w=self.bank["witness"][k//8-1]
        self.timed(w,CTX,"witness","before",k)
        before={m:p.w.tolist() for m,p in self.heads.items()}
        for m,p in self.heads.items():p.fit(self.cases)
        self.emit("fit",k=k,roots=roots,n=k,from_w=before,to_w={m:p.w.tolist() for m,p in self.heads.items()},bill=names(self.bill))
        self.timed(w,CTX,"witness","after",k)
    def finish(self):
        vec={m:{"draft":[],"current":[]} for m in A};cost={m:Counter() for m in A}
        for r in self.bank["panel"]:
            inc=self.incumbent(r,"panel")
            for m in A:
                row=self.natural(r,m,"panel")
                vec[m]["current"].append(inc["result"]);vec[m]["draft"].append(row["result"])
                cost[m].update(current=len(inc["trace"]),draft=len(row["trace"]))
        kept={}
        for m in A:
            result=v.select({s:tuple(z) for s,z in vec[m].items()},dict(cost[m]),("draft","current"))
            self.emit("select",arm=m,decision=result);kept[m]=result["role"]
        for r in self.bank["held"]:
            cache={};inc=self.incumbent(r,"held")
            self.natural(r,G,"held")
            for m in T:
                rr,p=self.timed(r,m,"held")
                if p:
                    key=tuple(p[:2])
                    if key in cache:assert cache[key][1]["trace"]==rr["trace"]
                    else:cache[key]=(m,rr)
            for m in A:
                if kept[m]=="current":self.incumbent(r,"held",m,"installed")
                else:self.natural(r,m,"held","installed")
            self.book(r,"held",rans=cache)
        return kept
    def study(self):
        self.emit("origin",i=self.i,seed=self.seed,world=self.world,banks=self.bank,modes={r:m for r,m in self.modes.items()},
                  token=self.token,source=self.parent,inc=self.line,online=self.online.weights(),prior=self.prior.weights())
        self.curve(0)
        for k in range(8,97,8):
            self.practice_block(k,self.bank["train"][k-8:k])
            if k in C["checks"]:self.curve(k)
        kept=self.finish()
        np.savez(O/f"{self.i}_timing.npz",**{m:p.w for m,p in self.heads.items()})
        torch.save(self.online.net.state_dict(),O/f"{self.i}_online.pt")
        result=dict(i=self.i,counts=self.count,bill=self.bill,kept=kept,inc=self.line,online=self.online.weights(),ordinary_steps=self.online.updates,extra_used=self.extra)
        self.emit("end",**result);return result

def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        e=Experiment(i)
        with gzip.open(O/f"{i}.jsonl.gz","xt",encoding="utf8",compresslevel=2) as f:e.log=f;z=e.study()
        save(O/f"{i}.json",z);return z
    except Exception:
        (O/f"{i}_failure.txt").write_text(traceback.format_exc(),encoding="utf8");raise
def main():
    O.mkdir()
    assert read(P333/"run1/exit.json")["complete"]
    files=[Path(__file__),HERE/"MODEL.md",HERE/"contract.json",REPO/"src/rfl_paired_timing_v334/__init__.py",
           P333/"run333.py",P333/"run1/start.json",P333/"run1/exit.json",
           *(P333/"run1"/(str(i)+s) for i in C["lives"] for s in (".json","_online.pt","_triad_context.npz")),
           *(prev.P332/"run1"/f"{i}_live_all.pt" for i in C["lives"])]
    pins={str(p.relative_to(REPO)):v.digest(p) for p in files}
    assert all(v.digest(REPO/path)==sha for path,sha in read(P333/"run1/start.json")["inputs"].items())
    save(O/"start.json",dict(utc=utc(),python=sys.version,torch=torch.__version__,inputs=pins,contract=C))
    t=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C["parallel_lives"]) as pool:
            for z in pool.map(work,C["lives"]):print("sealed",z["i"],dict(z["counts"]),flush=True)
        ok=True
    finally:
        done=[i for i in C["lives"] if (O/f"{i}.json").exists()];total=Counter()
        for i in done:total.update(read(O/f"{i}.json")["counts"])
        complete=ok and len(done)==8 and total["episodes"]<=C["limits"]["physical_rollouts_max"] and total["steps"]<=C["limits"]["physical_steps_max"]
        save(O/"exit.json",dict(complete=complete,lives=done,counts=total,utc=utc(),seconds=time.monotonic()-t))
        if ok:assert complete and all(v.digest(REPO/p)==h for p,h in pins.items())
if __name__=="__main__":main()
