"""Real pursuit, matched trials, whole actors. Pattern only receives payable public observations."""
from pathlib import Path
from dataclasses import dataclass
import hashlib
import json
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
V257=HERE.parent/"conditional_edits_v257"
sys.path.insert(0,str(V257))
import pursuit_lab as P
import pattern as M
C=json.loads((HERE/"contract.json").read_bytes())
BANK=None

def public_view(ob,recent,last):
    a,b,x,s=P.choice(ob,recent,last,want_flash=True)
    road=ob.image[0];D=P.W.DIR
    w=np.array(D[a],int)
    f=np.array(D[b%8],int)*s["intended_flash_distance"]
    def exits(off):
        xx,zz=10+off
        if not (1<=xx<20 and 1<=zz<20):
            return 9  # observation is out of view, not zero exits
        dx,dz=D.T
        ok=road[zz+dz,xx+dx].astype(bool)
        ok&=(dx==0)|(dz==0)|road[zz,xx+dx].astype(bool)|road[zz+dz,xx].astype(bool)
        return int(ok.sum())
    zz,xx=np.nonzero(ob.image[1])
    def near(off):
        if not len(zz):return 21
        return int(np.max(np.abs(np.stack((xx-10,zz-10),axis=1)-off),axis=1).min())
    bound=lambda a:a if a is not None else 21
    obs=dict(x=x,atoms=[bound(s["nearest_visible"]),bound(s["walk_to_threat"]),bound(s["flash_to_threat"]),s["intended_flash_distance"],
                        exits(w),exits(f),near(w),near(f),s["walks"],len(zz)],go=[a,b])
    return obs

def walks(world,steps):
    ob=world.observe();recent=[ob.hero];last=-1
    trace=[]
    for _ in range(steps):
        a=P.choice(ob,recent,last)
        ob,f=P.actual_step(world,a);trace.append(f)
        recent.append(ob.hero);last=a
        if world.done:break
    return ob,recent,last,trace

def make_starts(seed):
    pool={};rows=[]
    for i in range(C["paired_practice"]["start_attempts"]):
        world=P.W.World(BANK,seed,"train",i)
        ob,history,last,trace=walks(world,4*(i%8))
        d=dict(id=i,map=int(world.map_id),mode=int(world.mode),prefix=trace,terminal=bool(world.done),
               at=int(world.t),hero=[int(v) for v in ob.hero])
        if not world.done:
            d["obs"]=public_view(ob,history,last)
            pool[i]=(world,ob,history,last,d)
        rows.append(d)
    return rows,pool

def run_pair(i,pool):
    base,frame,trail,last,d=pool[i]
    view=d["obs"];horizon=C["paired_practice"]["paired_horizon"]
    def side(side):
        w=P.fork(base);ob=frame;recent=list(trail);previous=last;trace=[]
        for t in range(horizon):
            a=view["go"][side] if not t else P.choice(ob,recent,previous)
            ob,f=P.actual_step(w,a)
            trace.append(f);recent.append(ob.hero);previous=a%8
            if w.done:break
        return result(trace,horizon)
    a,b=side(0),side(1)
    diff=M.delta(a,b)
    return dict(id=i,obs=view,p=a,q=b,delta=diff,label=M.label(diff))

def result(trace,n):
    cap,term=trace[-1][-2:]
    pick=sum(v[3] for v in trace)
    return dict(req=[not cap and (len(trace)==n or term),pick>0],captured=cap,got=pick,steps=len(trace),trace=trace)

@dataclass(frozen=True)
class Actor:
    kind:str
    rep:tuple
    identity:str
    predictor:object

def fit(data,rep,kind="cell"):
    untrusted=list([v["id"],v["obs"]["x"],v["obs"]["atoms"],v["label"]] for v in data)
    raw=json.dumps([kind,rep,untrusted if kind!="walk" else []],separators=(",",":"),sort_keys=True)
    h=hashlib.sha256(raw.encode("ascii")).hexdigest()
    return Actor(kind,rep,h,None if kind=="walk" else M.Predictor(data,rep,rich=kind=="rich"))

def play(world,horizon,a):
    """Execute this exact frozen callable. No fit/keep/revision here."""
    w=P.fork(world);ob=w.observe();recent=[ob.hero];last=-1
    initial=list(map(int,ob.hero));trace=[];decisions=[]
    for t in range(horizon):
        if a.predictor is not None and ob.legal[8]:
            f=public_view(ob,recent,last)
            p=a.predictor.at(f);b=M.act(p);cmd=f["go"][b]
            decisions.append(dict(t=t,obs=f,p=p,side=b))
        else:
            cmd=P.choice(ob,recent,last)
        ob,raw=P.actual_step(w,cmd);trace.append(raw)
        recent.append(ob.hero);last=cmd%8
        if w.done:break
    saved=result(trace,horizon)
    return dict(actor=a.identity,initial=initial,decisions=decisions,**saved)

def case(seed):
    global BANK
    if BANK is None:BANK=P.W.MapBank(P.MAPS)
    rows,pool=make_starts(seed)
    available=list(pool)
    first=available[:C["paired_practice"]["warm_pairs"]]
    warm=[run_pair(i,pool) for i in first];data=list(warm)
    lookup={i:pool[i][-1]["obs"] for i in available}
    rest=available[len(first):]
    rng=np.random.default_rng(np.random.SeedSequence([258497,seed]))
    prio=rng.permutation(rest).tolist()
    selected,retro,waves=M.phase(data,rest,lookup,lambda i:run_pair(i,pool),prio)
    profiles={"walk":fit([],(),"walk"),"coarse":fit(data,()),"rich":fit(data,(),"rich"),
              "retro":fit(data,retro),"proposal":fit(data,selected)}
    n=C["whole"]["horizon"]
    def panel(phase,size,roles,train):
        items=[]
        for i in range(size):
            ticket=800+i if train else 2*i+1
            e=P.W.World(BANK,seed,phase,ticket)
            items.append(dict(id=ticket,map=int(e.map_id),mode=int(e.mode),
                 arms={k:play(e,n,profiles[k]) for k in roles}))
        return items
    trial=panel("train",C["whole"]["fresh_train_episodes"],C["whole"]["trial_modes"],True)
    repairs=[];harm=[]
    for v in trial:
        aa=v["arms"]
        diff=M.delta(aa["coarse"],aa["proposal"])
        for j,d in enumerate(diff):
            if d>0:repairs.append([v["id"],j])
            if d<0:harm.append([v["id"],j])
    retain=bool(repairs and not harm)
    profiles["retained"]=profiles["proposal"] if retain else profiles["coarse"]
    held=panel("v258-independent-report",C["whole"]["held_attempts"],C["whole"]["modes"],False)
    return dict(seed=seed,starts=rows,warm=warm,waves=waves,priority=prio,
                actors={k:dict(kind=a.kind,representation=a.rep,digest=a.identity) for k,a in profiles.items()},
                trial=trial,retention=dict(adopted=retain,repairs=repairs,harm=harm,exact=profiles["retained"].identity),
                held=held)
