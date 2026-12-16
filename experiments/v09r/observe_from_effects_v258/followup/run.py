"""Live failure -> true four-way same-state trial -> revise exact actor -> run whole."""
import os
for typ in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[typ]="1"
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,sys,time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import pursuit as W
import pattern as M
C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
BANK=None

def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def put(p,z):
    with p.open("x",encoding="utf8") as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)

def restore(path):
    with gzip.open(path,"rt",encoding="utf8") as f:z=json.load(f)
    data=z["warm"]+[e for w in z["waves"] for e in w["outcomes"]]
    tag=z["actors"]["retained"]
    a=W.fit(data,tuple(map(tuple,tag["representation"])),tag["kind"])
    assert a.identity==tag["digest"]
    return data,a

def action(ob,trail,last,predictor):
    if predictor is not None and ob.legal[8]:
        v=W.public_view(ob,trail,last)
        return v["go"][M.act(predictor.at(v))],v
    return W.P.choice(ob,trail,last),None

def gather(e,h,a):
    w=W.P.fork(e);ob=w.observe();recent=[ob.hero];last=-1;snapshot=None;trace=[]
    for t in range(h):
        cmd,v=action(ob,recent,last,a.predictor)
        if v is not None:
            snapshot=(W.P.fork(w),ob,list(recent),last,cmd,v)
        ob,r=W.P.actual_step(w,cmd)
        trace.append(r);recent.append(ob.hero);last=cmd%8
        if w.done:break
    return W.result(trace,h),snapshot

def trial_both(spec,actor,h):
    origin,frame,prior,previous,actual_cmd,initial=spec
    opts={}
    for strategy,response in (("walk",None),("actual_A",actor.predictor)):
        result={}
        for start in (0,1):
            w=W.P.fork(origin);ob=frame;recent=list(prior);last=previous;trace=[];log=[]
            for j in range(h):
                cmd,v=(initial["go"][start],None) if not j else action(ob,recent,last,response)
                if v is not None:log.append(dict(t=j,obs=v,side=int(cmd>=8)))
                ob,e=W.P.actual_step(w,cmd)
                trace.append(e);recent.append(ob.hero);last=cmd%8
                if w.done:break
            result["p" if start==0 else "q"]=dict(W.result(trace,h),decisions=log)
        d=M.delta(result["p"],result["q"])
        opts[strategy]=dict(result,delta=d,value=M.label(d))
    return dict(at=origin.t,first=actual_cmd,obs=initial,variants=opts)

class Revision:
    def __init__(self,anchor):
        self.anchor=anchor
        self.rows=[]
        self.cells=defaultdict(Counter)
    def at(self,obs):
        prior=self.anchor.predictor.at(obs);ks=M.key(self.anchor.rep,obs)
        n=self.cells.get(ks,Counter());num=sum(n.values())
        return [(n[i]+2*prior[i])/(num+2) for i in range(3)]
    def add(self,i,obs,y):
        self.rows.append([i,obs,y])
        self.cells[M.key(self.anchor.rep,obs)][y]+=1
    def actor(self,name):
        sig=hashlib.sha256(json.dumps([self.anchor.identity,self.rows],separators=(",",":")).encode("ascii")).hexdigest()
        return W.Actor(name,self.anchor.rep,sig,self)

def case(i):
    global BANK
    if BANK is None:BANK=W.P.W.MapBank(W.P.MAPS)
    s=C["source_seeds"]
    anchor_id=s["from"]+i;seed=s["new_from"]+i
    file=ROOT/"run1"/"data"/f"{anchor_id}.json.gz"
    _,a=restore(file)
    rv={"walk":Revision(a),"actual_A":Revision(a)}
    events=[]
    h=C["live"]["horizon"];trh=C["rehearsal"]["horizon"]
    for j in range(C["live"]["episodes"]):
        k=C["live"]["number_start"]+j
        w=W.P.W.World(BANK,seed,"train",k)
        n,snap=gather(w,h,a)
        e=dict(id=k,map=int(w.map_id),mode=int(w.mode),normal=n,rehearsal=None)
        if n["captured"]:
            assert snap is not None
            o=trial_both(snap,a,trh)
            live_choice="q" if o["first"]>=8 else "p"
            actual=o["variants"]["actual_A"][live_choice]["trace"]
            known=n["trace"][o["at"]:o["at"]+trh]
            assert actual==known
            yt=o["variants"]["actual_A"]["value"]
            o["forecast_before"]={name:r.at(o["obs"]) for name,r in rv.items()}
            o["without_update"]=a.predictor.at(o["obs"])
            for name,r in rv.items():r.add(k,o["obs"],o["variants"][name]["value"])
            o["forecast_after"]={name:r.at(o["obs"]) for name,r in rv.items()}
            e["rehearsal"]=o
        events.append(e)
    actors=dict(baseline=a,walk_edit=rv["walk"].actor("walk_edit"),aligned_edit=rv["actual_A"].actor("aligned_edit"))
    def panel(phase,idx,who):
        e=W.P.W.World(BANK,seed,phase,idx)
        return dict(id=idx,map=int(e.map_id),mode=int(e.mode),arms={k:W.play(e,h,actors[k]) for k in who})
    v=C["validation"]
    train=[panel("train",v["train_start"]+j,v["trial_arms"]) for j in range(v["train_episodes"])]
    outcomes={}
    for edit,kept in (("walk_edit","walk_retained"),("aligned_edit","aligned_retained")):
        gain=[];lose=[]
        for o in train:
            d=M.delta(o["arms"]["baseline"],o["arms"][edit])
            gain.extend([[o["id"],i] for i,q in enumerate(d) if q>0])
            lose.extend([[o["id"],i] for i,q in enumerate(d) if q<0])
        keep=bool(gain and not lose)
        actors[kept]=actors[edit] if keep else a
        outcomes[edit]=dict(adopt=keep,gain=gain,loss=lose,exact=actors[kept].identity)
    held=[panel("v258-aligned-held",v["held_start"]+2*j,v["held_arms"]) for j in range(v["held_episodes"])]
    r=dict(seed=seed,source=dict(seed=anchor_id,actor=a.identity,sha256=digest(file)),events=events,
        update_tables={k:v.rows for k,v in rv.items()},actors={k:dict(digest=v.identity,kind=v.kind,rep=v.rep) for k,v in actors.items()},
        trial=train,retention=outcomes,held=held)
    with gzip.open(OUT/"data"/f"{seed}.json.gz","xt",encoding="utf8",compresslevel=3) as f:json.dump(r,f,separators=(",",":"),allow_nan=False)
    trials=[q for e in events if (o:=e["rehearsal"]) for v in o["variants"].values() for k in ("p","q") for q in [v[k]]]
    return Counter(base_seeds=1,ordinary=len(events),ordinary_steps=sum(e["normal"]["steps"] for e in events),
        captured=sum(e["normal"]["captured"] for e in events),rehearsal_rollouts=len(trials),rehearsal_steps=sum(e["steps"] for e in trials),
        trial_rollouts=sum(len(o["arms"]) for o in train),trial_steps=sum(e["steps"] for o in train for e in o["arms"].values()),
        held_rollouts=sum(len(o["arms"]) for o in held),held_steps=sum(e["steps"] for o in held for e in o["arms"].values()))

def main():
    OUT.mkdir();(OUT/"data").mkdir()
    required=(HERE/"MODEL.md",HERE/"contract.json",HERE/"run.py",ROOT/"pattern.py",ROOT/"pursuit.py",W.P.KERNEL,
        W.V257/"pursuit_lab.py",W.V257/"scope.py",*sorted(W.P.MAPS.glob("90*.npz")),*sorted(W.P.MAPS.glob("90*.dist.npy")),
        *sorted((ROOT/"run1"/"data").glob("*.json.gz")))
    pins={str(p):digest(p) for p in required}
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins,lifetime_optimization=False))
    now=time.perf_counter();c=Counter()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i,v in enumerate(ex.map(case,range(C["source_seeds"]["count"]),chunksize=1),1):
            c.update(v)
            if i%8==0:print(f"{i} seeds: {time.perf_counter()-now:.1f}s",flush=True)
    assert all(digest(Path(p))==v for p,v in pins.items())
    assert c["ordinary"]+c["rehearsal_rollouts"]+c["trial_rollouts"]+c["held_rollouts"]<=C["limits"]["max_native_rollouts"]
    assert sum(v for k,v in c.items() if k.endswith("_steps"))<=C["limits"]["max_steps"]
    out=dict(exit=0,source_inputs=len(pins),counts=c,updates=0,seconds=time.perf_counter()-now)
    put(OUT/"native.json",out);print(json.dumps(out),flush=True)
if __name__=="__main__":main()
