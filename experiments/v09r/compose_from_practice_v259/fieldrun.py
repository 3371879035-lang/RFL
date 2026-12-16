"""All attempted edits here execute in the original pursuit world."""
from dataclasses import dataclass
from pathlib import Path
import gzip,hashlib,json,sys
import numpy as np
from compose import MAX, METHODS, Memory, Fragment, taken, task_delta, mark

HERE=Path(__file__).resolve().parent
V258=HERE.parent/"observe_from_effects_v258"
sys.path.insert(0,str(V258))
# Give the unchanged archive entry a distinct module name.
import importlib.util
def module(path,name):
    sp=importlib.util.spec_from_file_location(name,path)
    out=importlib.util.module_from_spec(sp)
    sys.modules[name]=out;sp.loader.exec_module(out)
    return out
W=module(V258/"pursuit.py","v258_pursuit_for_v259")
M=W.M
C=json.loads((HERE/"contract.json").read_bytes())
BANK=None

def file_for(i):
    t=C["archive"]
    return V258/"run1"/"data"/f'{t["anchor_seed_start"]+i}.json.gz',V258/"followup"/"run1"/"data"/f'{t["failure_seed_start"]+i}.json.gz'

def saved(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)

def restore(i):
    a0,b0=file_for(i)
    x,y=saved(a0),saved(b0)
    data=x["warm"]+[e for w in x["waves"] for e in w["outcomes"]]
    tag=x["actors"]["retained"]
    actor=W.fit(data,tuple(map(tuple,tag["representation"])),tag["kind"])
    assert actor.identity==y["source"]["actor"]==tag["digest"]
    archive=[]
    for e in y["events"]:
        q=e["rehearsal"]
        if q is None:continue
        pair=q["variants"]["actual_A"];ctx=M.key(actor.rep,q["obs"])
        for label,rval in (("p","q"),("q","p")):
            r=pair[label]
            obj=dict(trace=r["trace"],tokens=[8 if a[0]>=8 else 0 for a in r["trace"][:MAX]],forced=1)
            s=taken(obj)
            if s:
                archive.append(Fragment(f'a/{e["id"]}/{label}',ctx,s,mark(task_delta(pair[rval],r))))
    return actor,archive

@dataclass(frozen=True)
class Controller:
    base:object
    entries:tuple
    signature:str
    def get(self,ctx):
        return next((p for k,p in self.entries if ctx==k),())

def make_controller(base,entries):
    x=tuple((tuple(v["ctx"]),tuple(v["program"])) for v in entries)
    dig=base.identity if not x else hashlib.sha256(json.dumps([base.identity,x],separators=(",",":")).encode("ascii")).hexdigest()
    return Controller(base,x,dig)

def fresh(seed,phase,episode):
    e=W.P.W.World(BANK,seed,phase,episode)
    o=e.observe()
    return e,o,[o.hero],-1

def run(origin,controller,h,word=(),observe_failure=False):
    """Read-only choice state, actual game. Forced programs and adoption share the same interpreter."""
    source,ob,prior,last=origin
    w=W.P.fork(source)
    initial=list(map(int,ob.hero));recent=list(prior);path=[];tok=[];edits=[]
    keep_until=-1;todo=tuple(word);slots=[];capture=None;forced=0
    for t in range(h):
        frame=W.public_view(ob,recent,last) if ob.legal[8] else None
        if observe_failure and frame is not None:
            capture=(W.P.fork(w),ob,list(recent),last,frame)
        if not todo and t>=keep_until and frame is not None and controller.entries:
            context=M.key(controller.base.rep,frame)
            todo=controller.get(context)
            if todo:
                edits.append(dict(t=t,ctx=context,plan=todo,obs=frame))
                keep_until=t+C["common"]["step_budget"]
        if todo:
            token=todo[0];todo=todo[1:]
            mode=token//8
            if mode:
                assert frame is not None
                a=(frame["go"][1]%8+token%8)%8+8
            else:
                base_move=frame["go"][0] if frame is not None else W.P.choice(ob,recent,last)
                a=(base_move+token%8)%8
            if t<len(word):forced+=1
            slots.append([t,token,(a-token%8)%8+8*mode])
        else:
            a=frame["go"][M.act(controller.base.predictor.at(frame))] if frame is not None else W.P.choice(ob,recent,last)
            token=8 if a>=8 else 0
        ob,rr=W.P.actual_step(w,a)
        path.append(rr);tok.append(token);recent.append(ob.hero);last=a%8
        if w.done:break
    out=dict(W.result(path,h),actor=controller.signature,initial=initial,tokens=tok[:MAX],forced=forced,edits=edits,forced_slots=slots)
    return out,capture

def case(i):
    global BANK
    if BANK is None:BANK=W.P.W.MapBank(W.P.MAPS)
    base,archive=restore(i)
    A=make_controller(base,[])
    seeds=C["common"];lim=seeds["step_budget"];h=seeds["ordinary_horizon"]
    memories={mode:Memory(archive) for mode in METHODS}
    seed=C["new_seed_start"]+i
    rng=np.random.default_rng(np.random.SeedSequence([259292,seed]))
    incidents=[]
    for index in range(seeds["ordinary_episodes"]):
        ep=seeds["ordinary_episode_start"]+index
        start=fresh(seed,"train",ep);world=start[0]
        out,snap=run(start,A,h,observe_failure=True)
        row=dict(id=ep,map=int(world.map_id),mode=int(world.mode),ordinary=out,diagnosis=None)
        incidents.append(row)
        if not out["captured"]:continue
        source,frame,recent,last,obs=snap
        src=(source,frame,recent,last);ctx=M.key(base.rep,obs)
        ref,_=run(src,A,lim)
        assert ref["trace"]==out["trace"][source.t:source.t+lim]
        exploration=int(rng.integers(0,16))
        scout,_=run(src,A,lim,(exploration,))
        notice=dict(at=int(source.t),obs=obs,ctx=ctx,anchor=ref,scout=scout,scouted=exploration,arms={})
        row["diagnosis"]=notice
        ties=rng.random(2).tolist()
        notice["ties"]=ties
        for arm,mem in memories.items():
            mem.receipt(f"r/{ep}",ctx,(exploration,),ref,scout,scout)
            logs=[];prior=None
            for slot in range(2):
                guess=mem.propose(arm,ctx,slot,ties[slot],prior)
                s=guess["program"];prior=s
                full,_=run(src,A,lim,s)
                head,_=run(src,A,lim,s[:1])
                assert full["trace"][0]==head["trace"][0]
                event=f"{arm}/{ep}/{slot}"
                mem.receipt(event,ctx,s,ref,full,head)
                logs.append(dict(ref=event,proposed=guess,full=full,head=head,
                                 vs_A=task_delta(ref,full),vs_first=task_delta(head,full)))
            notice["arms"][arm]=logs
    policies={a:m.policies() for a,m in memories.items()}
    actors=dict(baseline=A,**{k:make_controller(base,v) for k,v in policies.items()})
    V=C["validation"]
    def panel(phase,number,n,roles,held):
        log=[]
        for j in range(n):
            ep=number+(2*j if held else j)
            p=fresh(seed,phase,ep);w=p[0]
            log.append(dict(id=ep,map=int(w.map_id),mode=int(w.mode),out={a:run(p,actors[a],V["horizon"])[0] for a in roles}))
        return log
    review=panel("train",V["start"],V["episodes"],actors,False)
    retained={}
    for name in METHODS:
        d0=[task_delta(e["out"]["baseline"],e["out"][name]) for e in review]
        yes=[[e["id"],j] for e,d in zip(review,d0) for j,v in enumerate(d) if v>0]
        no=[[e["id"],j] for e,d in zip(review,d0) for j,v in enumerate(d) if v<0]
        adopted=bool(yes and not no)
        who=actors[name] if adopted else A
        actors[name+"_retained"]=who
        retained[name]=dict(keep=adopted,support=yes,refute=no,identity=who.signature)
    hold=panel("v259-report-fresh",V["held_start"],V["held_episodes"],V["held_roles"],True)
    return dict(seed=seed,base=base.identity,rep=base.rep,archive=[dict(src=f.src,ctx=f.context,seq=f.program,y=f.effect) for f in archive],
         events=incidents,policies=policies,actors={k:a.signature for k,a in actors.items()},
         validation=review,retention=retained,held=hold)
