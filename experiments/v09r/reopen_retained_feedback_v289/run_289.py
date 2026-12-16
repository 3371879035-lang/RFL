"""Common live adoption, then fresh feedback reopens the actual retained edit."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V288=HERE.parent/"whole_feedback_choice_v288"
sys.path[:0]=[str(REPO/"src"),str(V288)]
from run_288 import learn,Arena,Ledger,Policy,emit,write,digest,V287,V286,V284,PREV
from run_287 import run_block
from rfl_whole_choice import PanelTap
from rfl_retention import Link,Pair,narrowed,query_priority,select

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def make_link(actor,parent,sibling,source,events):
    assert actor.layers[:-1]==parent.layers and len(actor.layers[-1])==1
    tick=actor.layers[-1][0].at
    sites=[]
    for e in events:
        if tick<len(e["trace"]):
            v=e["trace"][tick]["at"]
            x=tuple(v["x"])
            if v["action"]!=parent.action(tick,x,v["base"]):
                sites.append(x)
    return Link(parent,sibling,tick,source,tuple(sites))


def enrol(arena,seed,limits):
    current=Policy()
    notebook=Ledger(True)
    trials=[]
    n=limits["discovery_ordinary"]+limits["batches"]*limits["ordinary_per_batch"]
    for i,reg in enumerate(limits["enrol_regions"]):
        roots=arena.allocate(i*1000,n,reg)
        panel=arena.allocate(i*1000+100,limits["panel"],reg)
        tap=PanelTap(arena,panel)
        evidence,actor=learn(tap,roots,panel,current,notebook,"practice_choice",seed,i,limits)
        trials.append(dict(region=reg,record=evidence))
        pick=evidence["choice"]["role"]
        if pick!="current":
            actual,_,_=tap.complete()
            assert actor is actual[pick]
            alternative=actual.get("ungated" if pick=="proposed" else "proposed")
            runs=[e for e in evidence["feedback"]["events"] if e.get("role")=="whole_"+pick]
            return trials,actor,make_link(actor,current,alternative,(i,"enrol_"+pick),runs),{current:notebook}
    return trials,None,None,{}


def practice(arena,roots,active,link,arm,rng,limits):
    events=[]
    pairs=[]
    width=limits["ordinary_per_batch"]
    t=link.tick
    for i in range(limits["review_banks"]):
        ids=roots[i*width:(i+1)*width]
        ready={}
        visits={}
        shots=[]
        for id in ids:
            handle=arena.session(id,active)
            paid,site=handle.pause(t)
            ready[id]=handle
            shots.append(dict(case=id,paid=paid,visit=asdict(site) if site is not None else None))
            if site is not None and site.action!=link.parent.action(t,site.x,site.base):
                visits[id]=site
        events.append(dict(kind="review_prefix",batch=i,at=t,sites=shots,eligible=tuple(visits)))
        pre=rng.sample(list(visits),min(limits["prospective_per_bank"],len(visits)))
        for id in pre:
            events.append(dict(kind="review_question",role="prospective",case=id,
                               before=asdict(visits[id]),ordinary_result=None))
        actual={id:emit(events,"ordinary_review",id,engine.finish()) for id,engine in ready.items()}

        def test(id,role):
            live=actual[id]
            parent=emit(events,"review_parent",id,arena.session(id,link.parent).finish())
            assert live.trace[:t]==parent.trace[:t]
            assert visits[id]==live.trace[t].at
            assert parent.trace[t].at.x==live.trace[t].at.x and parent.trace[t].at.action!=visits[id].action
            fresh=Pair(id,visits[id],parent.trace[t].at,live.result,parent.result)
            pairs.append(fresh)
            events.append(dict(kind="review_answer",role=role,data=asdict(fresh)))
        for id in pre:
            test(id,"prospective")
        failed=[(id,v,actual[id].result) for id,v in visits.items() if id not in pre and actual[id].result!=3]
        for _ in range(min(limits["failed_per_bank"],len(failed))):
            priorities=query_priority(failed,pairs,link.seen)
            if arm=="feedback_context":
                value=max(priorities.values())
                chosen=rng.choice([s for s in failed if priorities[s[0]]==value])
            else:
                chosen=rng.choice(failed)
            id,site,y=chosen
            events.append(dict(kind="review_question",role="failed",case=id,ordinary_result=y,before=asdict(site),
                               ranking={i:val for i,val in priorities.items()},eligible=tuple(s[0] for s in failed)))
            failed.remove(chosen)
            test(id,"failed")
    return events,pairs


def follow(arena,roots,panel,current,links,notebooks,mode,seed,i,limits):
    lineage=links.get(current)
    notebook=notebooks.setdefault(current,Ledger(True))
    reduced=limits["ordinary_generic_batches_if_review"] if lineage is not None else limits["batches"]
    n=limits["discovery_ordinary"]+reduced*limits["ordinary_per_batch"]
    generic,draft=run_block(arena,roots[:n],(),current,notebook,limits["intake"],
                              Random(seed*65537+10+i),dict(limits,batches=reduced))
    review,pairs=(practice(arena,roots[n:],current,lineage,mode,Random(seed*131071+i),limits)
                  if lineage is not None else ([],[]))
    tightened,why=narrowed(current,lineage,pairs) if lineage is not None else (None,None)
    candidates={"current":current}

    def add(name,actor):
        if actor is not None and actor not in candidates.values():
            candidates[name]=actor
    add("draft",draft)
    if generic["reasons"] is not None:
        e=draft.layers[-1][0]
        add("draft_ungated",Policy((*current.layers,(replace(e,cut=None,side=0),))))
    if lineage is not None:
        add("parent",lineage.parent)
        add("sibling",lineage.sibling)
    add("narrowed",tightened)
    priority=list(candidates)
    Random(seed*524287+i).shuffle(priority)
    confirmation=[]
    observations={k:[] for k in candidates}
    for id in panel:
        for role,p in candidates.items():
            observations[role].append(emit(confirmation,"whole_"+role,id,arena.session(id,p).finish()))
    verdict=select({k:tuple(r.result for r in arr) for k,arr in observations.items()},
                   {k:sum(len(r.trace) for r in arr) for k,arr in observations.items()},tuple(priority))
    role=verdict["role"]
    actor=candidates[role]
    winning=[e for e in confirmation if e["role"]=="whole_"+role]
    if role in ("draft","draft_ungated"):
        other=candidates.get("draft_ungated" if role=="draft" else "draft")
        links[actor]=make_link(actor,current,other,(i,role),winning)
    elif role in ("narrowed","sibling"):
        links[actor]=make_link(actor,lineage.parent,current,(i,role),winning)
    return dict(generic=generic,review=review,learned_boundary=asdict(why) if why else None,
                arms={k:asdict(v) for k,v in candidates.items()},complete=confirmation,
                choice=verdict,lineage=asdict(lineage) if lineage is not None else None),actor


def life(seed):
    arena=Arena(seed)
    starting,base,connection,mem=enrol(arena,seed,C)
    totals={a:Counter() for a in ("enrol",*C["arms"])}
    history=[]
    held={}

    def tally(which,events):
        for e in events:
            if e["kind"]=="run":
                totals[which][e["role"]]+=1
                totals[which]["steps"]+=len(e["trace"])
                totals[which]["executions"]+=1

    for o in starting:
        tally("enrol",o["record"]["feedback"]["events"])
    if base is not None:
        arms=C["arms"]
        active={a:base for a in arms}
        notebooks={a:{p:deepcopy(m) for p,m in mem.items()} for a in arms}
        links={a:{base:connection} for a in arms}
        n=C["discovery_ordinary"]+C["batches"]*C["ordinary_per_batch"]

        def hold(k):
            regions={}
            for j,reg in enumerate(C["held_regions"]):
                cases=arena.allocate(100000+k*1000+j*100,C["held_each"],reg)
                roles={}
                for a in arms:
                    rows=[]
                    for id in cases:
                        emit(rows,"held",id,arena.session(id,active[a]).finish())
                    tally(a,rows)
                    roles[a]=rows
                regions[reg]=roles
            held[k]=regions

        hold(0)
        for i,reg in enumerate(C["regions"]):
            roots=arena.allocate((10+i)*1000,n,reg)
            panel=arena.allocate((10+i)*1000+100,C["panel"],reg)
            rows={}
            for a in arms:
                log,actor=follow(arena,roots,panel,active[a],links[a],notebooks[a],a,seed,i,C)
                active[a]=actor
                for stage in (log["generic"]["events"],log["review"],log["complete"]):
                    tally(a,stage)
                totals[a]["selected_"+log["choice"]["role"]]+=1
                rows[a]=log
            history.append(dict(region=reg,arms=rows))
            if i+1 in C["held_rounds"]:
                hold(i+1)
        final={a:asdict(p) for a,p in active.items()}
    else:
        final={}
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(dict(seed=seed,worlds=arena.archive(),enrol=starting,adopted=base is not None,
                           first_link=asdict(connection) if connection else None,
                           history=history,held=held,totals=totals,final=final),
                      f,separators=(",",":"),allow_nan=False)
    return base is not None,totals


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    paths=[HERE/n for n in ("MODEL.md","contract.json","run_289.py","test_289.py")]
    paths += [V288/n for n in ("run_288.py","contract.json")]
    paths += [V287/n for n in ("run_287.py","contract.json")]
    paths += [V286/n for n in ("run_286.py","contract.json","arena.py")]
    paths += [V284/"dispatch.py",PREV/"port.py"]
    paths += [REPO/"src"/p for p in ("rfl_retention/__init__.py","rfl_whole_choice/__init__.py",
              "rfl_directional/__init__.py","rfl_hypotheses/__init__.py","rfl_decisions/__init__.py",
              "rfl_practice/__init__.py","rfl_practice/loop.py")]
    pins={str(p.relative_to(REPO)):digest(p) for p in paths}
    started,ok=time.perf_counter(),1
    write(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),contract=C,inputs=pins))
    sums={a:Counter() for a in ("enrol",*C["arms"])}
    enrolled=[]
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed,(eligible,totals) in zip(C["candidate_seeds"],pool.map(life,C["candidate_seeds"])):
                for a,q in totals.items():
                    sums[a].update(q)
                if eligible:
                    enrolled.append(seed)
                print(seed,eligible,[q["steps"] for q in totals.values()],flush=True)
        assert sum(q["steps"] for q in sums.values())<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        ok=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=ok,totals=sums,parameter_updates=0,enrolled=enrolled,
                                  utc=datetime.now(timezone.utc).isoformat(),elapsed=time.perf_counter()-started,
                                  unchanged=all(digest(REPO/p)==h for p,h in pins.items())))


if __name__=="__main__":
    main()
