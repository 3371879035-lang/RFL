"""Learn an error model from actual previous practices only; independent whole-plan evaluation."""
import sys,time,gzip,json,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
import run336 as parent
from review336 import Equations
from rfl_reopen_default_v336 import Contrast,Basis,FrozenEarly,Reopen,relation
from rfl_practice_or_adopt_v335 import Decision
import torch
old=parent.old;v,read,save,utc=parent.v,parent.read,parent.save,parent.utc
C=read(HERE/"contract.json");R=HERE/"run1";T=ROOT/"run1"
class StoredBasis(Basis):
    def __init__(self,p):self.center=p["center"];self.scale=p["scale"];self.nodes=p["nodes"];self.width=float(p["width"])
class Head(Contrast):
    def __init__(self,p):self.basis=StoredBasis(p);self.context=True;self.w=p["active"]
def records(i,pack):
    model=Equations(read(T/"historic_pairs.json"),i,pack)
    rows=[];n=0
    with gzip.open(T/f"{i}.jsonl.gz","rt",encoding="utf8") as f:
        for line in f:
            q=json.loads(line);ev=q["event"]
            if ev=="request":
                request=q;buf={}
                for r in q["bought"]["active"]:
                    s=q["sites"][str(r)]["site"];a,d=model.choice(s,False)
                    buf[r]=dict(root=r,batch=q["k"],raw=a,d=d.tolist())
            if ev=="answer" and "active" in q["buyers"]:
                buf[q["root"]]["ys"]=q["KON"]
            if ev=="update":
                rs=[r for r in request["roots"] if r in buf]
                rows.extend(buf[r] for r in rs)
                model.update([(request["sites"][str(r)]["site"],buf[r]["ys"]) for r in rs]);n+=1
                if n==8:break
    assert n==8 and len(rows)==48 and np.allclose(model.w,pack["active"])
    return rows
def surface(d,raw,j,scale,kind):
    if kind=="bias":return np.ones(1)
    v=(d[j-1],(-1 if j==1 else 1)*d[2])
    ret=[1.,*np.tanh(np.asarray(v)/scale)]
    if kind=="conditional":ret.extend((float(raw==j),float(raw==0)))
    return np.array(ret)
class Calibrator:
    def __init__(self,head,rows,kind):
        self.head,self.kind=head,kind;self.scales={};self.w={}
        if kind in ("raw","direct"):return
        for j in (1,2):
            val=np.array([[r["d"][j-1],(-1 if j==1 else 1)*r["d"][2]] for r in rows])
            s=np.sqrt(np.mean(val**2,axis=0));s=np.where(s>0,s,1.);self.scales[j]=s
            X=np.array([surface(r["d"],r["raw"],j,s,kind) for r in rows]);y=np.array([relation(r["ys"][j],r["ys"][0])-r["d"][j-1] for r in rows])
            self.w[j]=np.linalg.solve(4*np.eye(X.shape[1])+X.T@X,X.T@y)
    def choose(self,x,acts,binary=False):
        raw,d=self.head.choose(x,acts);v=[0.,d[0],d[1]]
        if self.kind not in ("raw","direct"):
            for j in (1,2):v[j]+=float(surface(d,raw,j,self.scales[j],self.kind)@self.w[j])
        arm=raw if self.kind=="raw" else max((1,0,2),key=lambda i:v[i])
        return arm,[*d,v[1],v[2]]
class Follow(old.Experiment):
    def __init__(self,i):
        super().__init__(i);self.seed=C["seed"]+i
        with np.load(T/f"{i}_head.npz") as store:pack=dict(store.items())
        self.paid=records(i,pack);head=Head(pack);self.models={m:Calibrator(head,self.paid,m) for m in ("raw","direct","bias","scores","conditional")}
        with np.load(parent.P335/"run1"/f"{i}_memory.npz") as p:self.early=FrozenEarly(p)
        with np.load(parent.P334/"run1"/f"{i}_timing.npz") as p:self.heads["context"].w=p["context"]
        self.chosen=read(T/f"{i}.json")["kept"]["active"];self.arena=v.ChangingArena(self.seed);self.arena.set_world(self.world)
        self.bank={};self.modes={}
        for j,(k,(off,n)) in enumerate(C["banks"].items()):
            g=[self.arena.allocate(off+1000*l,n,z) for l,z in enumerate(("A","B","C"))]
            roots=[g[l][h] for h in range(n) for l in range(3)];self.bank[k]=roots
            self.modes.update(zip(roots,old.prev.slots(self.seed*53+137*j,len(roots)),strict=True))
    def run(self,r,arm,phase,tag="policy",as_name=None):
        label=arm if as_name is None else as_name
        if arm=="base":return self.reference(r,phase,label,tag)
        if arm=="incumbent" and self.chosen=="current":return self.incumbent(r,phase,label,tag)
        m="raw" if arm=="incumbent" else arm
        d=Reopen(Decision(self.prior,self.modes[r],self.seed,self.heads["context"],"info",{"info":self.early}),m,self.models)
        row=self.policy(r,label,d,phase,tag)
        self.emit("choose",phase=phase,arm=label,root=r,tag=tag,site=d.site)
        return row
    def study(self):
        ck={k:{"scale":{j:x.tolist() for j,x in obj.scales.items()},"w":{j:x.tolist() for j,x in obj.w.items()}} for k,obj in self.models.items()}
        save(R/f"{self.i}_fit.json",dict(practice=self.paid,calibrators=ck))
        self.emit("origin",i=self.i,seed=self.seed,modes=self.modes,banks=self.bank,previous=self.chosen)
        results={"current":[],"draft":[]};cost=Counter()
        for r in self.bank["panel"]:
            for j,m in (("current","incumbent"),("draft","conditional")):
                row=self.run(r,m,"panel");results[j].append(row["result"]);cost[j]+=len(row["trace"])
        retained=v.select({k:tuple(zs) for k,zs in results.items()},dict(cost),("draft","current"));self.emit("retain",verdict=retained)
        for r in self.bank["held"]:
            rows={m:self.run(r,m,"held") for m in C["arms"]}
            chosen="conditional" if retained["role"]=="draft" else "incumbent"
            installed=self.run(r,chosen,"held","installed","installed");assert installed["trace"]==rows[chosen]["trace"]
        return dict(i=self.i,counts=self.count,kept=retained["role"],previous=self.chosen)
def work(i):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    try:
        with gzip.open(R/f"{i}.jsonl.gz","xt",encoding="utf8",compresslevel=2) as f:
            a=Follow(i);a.log=f;q=a.study();a.emit("end",**q)
        save(R/f"{i}.json",q);print("done",i,flush=True)
    except Exception:
        (R/f"{i}_error.txt").write_text(traceback.format_exc(),encoding="utf8");raise
def main():
    R.mkdir();files=[HERE/"contract.json",HERE/"MODEL.md",Path(__file__),ROOT/"run336.py",ROOT/"review336.py",T/"exit.json",T/"historic_pairs.json",
                       *(T/(str(i)+s) for i in C["sources"] for s in (".jsonl.gz",".json","_head.npz"))]
    save(R/"start.json",dict(utc=utc(),contract=C,inputs={p.relative_to(parent.REPO).as_posix():v.digest(p) for p in files}))
    t=time.monotonic();ok=False
    try:
        with ProcessPoolExecutor(max_workers=C["budget"]["parallel"]) as ex:list(ex.map(work,C["sources"]))
        ok=True
    finally:
        done=[i for i in C["sources"] if (R/f"{i}.json").exists()];z=Counter()
        for i in done:z.update(read(R/f"{i}.json")["counts"])
        complete=ok and len(done)==8 and z["episodes"]==C["budget"]["max_episodes"] and z["steps"]<=C["budget"]["max_steps"]
        save(R/"exit.json",dict(utc=utc(),complete=complete,counts=z,done=done,seconds=time.monotonic()-t))
        if ok:assert complete
if __name__=="__main__":main()
