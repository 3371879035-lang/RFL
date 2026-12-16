"""Let failed outcomes generate new physical questions at newly chosen positions."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V294 = HERE.parent/"reopened_continuations_v294"
sys.path[:0] = [str(REPO/"src"),str(V294)]
from run_294 import (StudyArena,V293,digest,execute,fired,historical,inherited_pins,opportunity,
                     original_description,restore,rooted,roots,tally,write)
from rfl_applicability import Applicable,Memory
from rfl_reposition import Experience,Intervention,Mended,announce,locations
from rfl_retention import select
from rfl_sequences import Program

C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"


def describe(a):
    if isinstance(a,Mended):
        return dict(kind="mended",known=describe(a.backbone),
                    evidence=[(x.root,x.tick,x.incumbent,x.action,x.choice,x.supported) for x in a.experience])
    return original_description(a)


def ask_scope(arena,events,case,old,head,joint):
    x=case["case"]
    first,tail=old.moves
    c=execute(arena,events,x,old.anchor,"reserve_anchor")
    if fired(old.anchor,tail,case):
        h=execute(arena,events,x,head,"reserve_complement","fixed_place")
        j=case
        changed="head"
    else:
        h=case
        j=execute(arena,events,x,joint,"reserve_complement","fixed_place")
        changed="joint"
    fact=rooted(old,c,h,j)
    events.append(dict(kind="old_extra",case=x,changed=changed,fact=asdict(fact)))
    return fact


def prepare(arena,events,old,c,seed):
    h=Program(old.anchor,old.moves[:1])
    j=Program(old.anchor,old.moves)
    seq={}
    pool=[]
    base=[]
    fixed=[]
    t=old.moves[1].tick
    rng=Random(seed*47059)
    for idx,z in enumerate(c["zones"]):
        ids=arena.allocate(10000+100*idx,c["ordinary_each"],z)
        actual=[execute(arena,events,r,old,"ordinary_reuse") for r in ids]
        failed=[r for r in actual if r["result"]!=3 and fired(old.anchor,old.moves[0],r)]
        selected=rng.sample(failed,min(len(failed),c["main_queries_each"]))
        events.append(dict(kind="review",zone=z,failed=sum(x["result"]!=3 for x in actual),
                           first_executed=[x["case"] for x in failed],selected=[x["case"] for x in selected]))
        for a in selected:
            x=a["case"]
            r=[execute(arena,events,x,p,"review_"+n) for n,p in (("C",old.anchor),("H",h),("J",j))]
            f=rooted(old,*r)
            assert a["trace"]==(r[2] if fired(old.anchor,old.moves[1],a) else r[1])["trace"]
            base.append(f)
            points=locations(a,*r)
            seq[x]=(a,r,points)
            if points:
                pool.append(x)
            if any(q.tick==t for q in points):
                fixed.append(x)
            events.append(dict(kind="comparison",case=x,fact=asdict(f),
                               domain=[asdict(q) for q in points]))

    spare={}
    for x in roots(arena,20000,c["zones"],c["ordinary_each"]):
        a=execute(arena,events,x,old,"ordinary_reserve")
        if a["result"]!=3 and fired(old.anchor,old.moves[0],a) and opportunity(old,a):
            spare[x]=a
    rng.shuffle(pool)
    rng.shuffle(fixed)
    reserve=list(spare)
    rng.shuffle(reserve)
    n=min(len(pool),len(fixed)+len(reserve),c["extra_max"])
    chosen=pool[:n]
    same={r for r in chosen if r in fixed}
    extra=iter([r for r in fixed if r not in same]+reserve)
    paired=[r if r in same else next(extra) for r in chosen]
    events.append(dict(kind="allocation",open_pool=pool,fixed_pool=fixed,extra_pool=reserve,
                       selected=chosen,fixed_for_slots=paired))
    return seq,base,chosen,paired,h,j,spare


def learn(arena,events,old,prior,c,seed):
    arms=c["arms"]
    seq,base,chosen,fixed,h,j,spare=prepare(arena,events,old,c,seed)
    recall={a:[*prior,*base] for a in arms}
    experiences={a:[] for a in arms}
    tail=old.moves[1]
    for slot,(where,other) in enumerate(zip(chosen,fixed,strict=True)):
        for a in arms:
            case=other if a=="fixed_place" else where
            if case in spare:
                assert a=="fixed_place"
                recall[a].append(ask_scope(arena,events,spare[case],old,h,j))
                continue
            live,refs,domain=seq[case]
            options=tuple(q for q in domain if a!="fixed_place" or q.tick==tail.tick)
            q,action,p=announce(options,experiences[a],a,seed*65537+case*223,c["neighbors"])
            events.append(dict(kind="question",arm=a,case=case,slot=slot,location=asdict(q),
                               action=action,reading=p))
            actor=Intervention(old.anchor,old.moves,old,q,action)
            reply=execute(arena,events,case,actor,"physical_try",a)
            t=q.tick
            assert live["trace"][:t]==reply["trace"][:t]
            assert tuple(reply["trace"][t]["at"]["x"])==q.state and reply["trace"][t]["at"]["action"]==action
            x=Experience(case,t,q.goal,q.state,q.incumbent,action,
                         tuple(g["result"] for g in (live,*refs)),reply["result"])
            experiences[a].append(x)
            events.append(dict(kind="received",arm=a,case=case,supported=x.supported,evidence=asdict(x)))
    corrected,models={},{}
    for a in arms:
        m=Memory.from_trials(recall[a],c["neighbors"])
        base=Applicable(old.anchor,old.moves,"factorized",m,3)
        corrected[a]=base
        models[a]=Mended(old.anchor,old.moves,base,tuple(experiences[a]))
    return corrected,models


def measure(arena,events,arm,actors,starts,seed,tag):
    pool={}
    for n,p in actors.items():
        if p not in pool.values():
            pool[n]=p
    events.append(dict(kind="candidates",phase=tag,arm=arm,definitions={n:describe(p) for n,p in pool.items()}))
    profiles,cost={n:[] for n in pool},{n:0 for n in pool}
    for r in starts:
        for n,p in pool.items():
            trace=execute(arena,events,r,p,tag+"_"+n,arm)
            profiles[n].append(trace["result"])
            cost[n]+=len(trace["trace"])
    order=list(pool)
    Random(seed*11777+len(tag)).shuffle(order)
    d=select({n:tuple(v) for n,v in profiles.items()},cost,tuple(order))
    events.append(dict(kind="choice",phase=tag,arm=arm,decision=d))
    return pool[d["role"]]


def study(arena,seed,i,source,c):
    events=[]
    prior,old=restore(source,c["neighbors"])
    re,proposal=learn(arena,events,old,prior,c,seed)
    panel=roots(arena,30000,c["zones"],c["whole_each"])
    future=roots(arena,40000,c["zones"],c["future_each"])
    second=roots(arena,50000,c["zones"],c["recheck_each"])
    held=roots(arena,60000,c["zones"],c["held_each"])
    anchor=old.anchor
    static=dict(anchor=anchor,head=Program(anchor,old.moves[:1]),tail=Program(anchor,old.moves[1:]),
                joint=Program(anchor,old.moves))
    active={}
    for a in c["arms"]:
        current=measure(arena,events,a,dict(current=old,**static,revised=re[a],proposal=proposal[a]),
                        panel,seed,"whole")
        for r in future:
            execute(arena,events,r,current,"ordinary_after",a)
        active[a]=measure(arena,events,a,dict(current=current,prior=old,revised=re[a]),second,seed,"recheck")
    for r in held:
        execute(arena,events,r,old,"held_prior")
        for a in c["arms"]:
            execute(arena,events,r,active[a],"held",a)
    return dict(seed=seed,history=i,events=events,final={a:describe(p) for a,p in active.items()},totals=tally(events))


def life(task):
    i,seed,x=task
    a=StudyArena(seed)
    z=study(a,seed,i,x,C)
    z["worlds"]=a.archive()
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return z["totals"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    src,paths=historical(C)
    for d in (HERE,V294,V293):
        paths.extend(d/n for n in ("MODEL.md","contract.json","run_"+d.name.rsplit("_v",1)[1]+".py",
                                    "test_"+d.name.rsplit("_v",1)[1]+".py"))
    paths.extend(REPO/"src"/p/"__init__.py" for p in ("rfl_applicability","rfl_reopen","rfl_reposition"))
    pins=inherited_pins() | {str(p.relative_to(REPO)):digest(p) for p in paths}
    jobs=[(i,C["seed_start"]+i*C["repeats"]+j,x) for i,x in enumerate(src) for j in range(C["repeats"])]
    write(OUT/"start.json",dict(contract=C,inputs=pins,sources=src,utc=datetime.now(timezone.utc).isoformat()))
    started,code=time.perf_counter(),1
    totals=Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,seed,_),q in zip(jobs,pool.map(life,jobs),strict=True):
                totals.update(q)
                print(seed,q["executions"],q["steps"],flush=True)
        assert totals["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,parameter_updates=0,
              unchanged=all(digest(REPO/p)==h for p,h in pins.items()),elapsed=time.perf_counter()-started,
              utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
