"""When two real policies both fail, use paid practice to find a real third action."""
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
V289=HERE.parent/"reopen_retained_feedback_v289"
sys.path[:0]=[str(REPO/"src"),str(V289)]
from run_289 import enrol,practice,Arena,Ledger,Policy,emit,write,digest,V288,V287,V286,V284,PREV,run_block
from rfl_decisions import Visit
from rfl_retention import Link,Pair,query_priority,select
from rfl_third import (Trio,make_local,forecasts,action_hypothesis,aligned_layers,narrow_policy,prepare_third)

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def actual_visit(v):
    return Visit(v["t"],tuple(v["x"]),v["base"],v["action"])


def link_from(actor,parent,sibling,source,runs):
    _,_,_,t=aligned_layers(actor,parent)
    seen=[]
    for e in runs:
        if t<len(e["trace"]):
            v=e["trace"][t]["at"]
            if v["action"]!=parent.action(t,v["x"],v["base"]):
                seen.append(tuple(v["x"]))
    return Link(parent,sibling,t,source,tuple(seen))


def additional(arena,current,link,generic,review,pairs,arm,seed,i,c):
    live={e["case"]:e for e in review if e.get("role")=="ordinary_review"}
    parent={e["case"]:e for e in review if e.get("role")=="review_parent"}
    t=link.tick
    events,trios=[],[]
    library=[make_local(e["case"],step) for e in (*generic,*review)
             if e["kind"]=="run" for step in e["trace"]]
    root_rng=Random(seed*209759+i)
    action_rng=Random(seed*466153+i)
    for _ in range(c["extra_trials"]):
        used={q.pair.case for q in trios}
        dual=[q for q in pairs if q.live_result!=3 and q.parent_result!=3 and q.case not in used]
        if dual and arm!="parent_only":
            pair=root_rng.choice(dual)
            id=pair.case
            choices=tuple(x for x in range(4) if x not in (pair.live.action,pair.parent.action))
            view=forecasts(library,pair.live,make_local(id,live[id]["trace"][t]),
                           make_local(id,parent[id]["trace"][t]),choices,c["local_neighbors"])
            new=action_hypothesis(view,arm=="third_random",action_rng)
            events.append(dict(kind="third_question",case=id,live=pair.live_result,parent=pair.parent_result,
                               eligible=tuple(q.case for q in dual),selected=new,prediction=view))
            run=emit(events,"third_replay",id,arena.session(id,current,override=(t,new)).finish())
            raw=events[-1]
            assert live[id]["trace"][:t]==raw["trace"][:t] and parent[id]["trace"][:t]==raw["trace"][:t]
            assert run.trace[t].at.x==pair.live.x and run.trace[t].at.action==new
            trio=Trio(pair,run.trace[t].at,run.result)
            trios.append(trio)
            events.append(dict(kind="third_answer",data=asdict(trio),improves_both=trio.improves_both))
            library.extend(make_local(id,step) for step in raw["trace"])
            continue

        available=[]
        for id,r in live.items():
            if id in parent or r["result"]==3 or len(r["trace"])<=t:
                continue
            x=actual_visit(r["trace"][t]["at"])
            if link.parent.action(t,x.x,x.base)!=x.action:
                available.append((id,x,r["result"]))
        if not available:
            break
        scores=query_priority(available,pairs,link.seen)
        best=max(scores.values())
        id,v,r=root_rng.choice([q for q in available if scores[q[0]]==best])
        events.append(dict(kind="extra_parent_question",case=id,at=asdict(v),ordinary_result=r,
                           ranks=scores))
        a=emit(events,"extra_parent",id,arena.session(id,link.parent).finish())
        raw=events[-1]
        assert live[id]["trace"][:t]==raw["trace"][:t]
        assert a.trace[t].at.x==v.x and a.trace[t].at.action!=v.action
        p=Pair(id,v,a.trace[t].at,r,a.result)
        pairs.append(p)
        parent[id]=raw
        events.append(dict(kind="extra_parent_answer",data=asdict(p)))
        library.extend(make_local(id,step) for step in raw["trace"])
    return events,trios


def follow(arena,roots,panel,current,links,notebooks,arm,seed,i,c):
    lineage=links.get(current)
    notebook=notebooks.setdefault(current,Ledger(True))
    b=c["ordinary_generic_batches_if_review"] if lineage is not None else c["batches"]
    n=c["discovery_ordinary"]+b*c["ordinary_per_batch"]
    generic,draft=run_block(arena,roots[:n],(),current,notebook,c["intake"],
                              Random(seed*65537+10+i),dict(c,batches=b))
    review,extra,pairs,trios=[],[],[],[]
    narrow,why,third,support=None,None,None,None
    if lineage is not None:
        review,pairs=practice(arena,roots[n:],current,lineage,"uniform_failed_context",Random(seed*131071+i),c)
        extra,trios=additional(arena,current,lineage,generic["events"],review,pairs,arm,seed,i,c)
        narrow,why=narrow_policy(current,lineage.parent,pairs)
        third,support=prepare_third(current,lineage.parent,trios)

    policies={"current":current}
    def add(label,actor):
        if actor is not None and actor not in policies.values():
            policies[label]=actor
    add("draft",draft)
    if generic["reasons"] is not None:
        e=draft.layers[-1][0]
        add("draft_ungated",Policy((*current.layers,(replace(e,cut=None,side=0),))))
    if lineage is not None:
        add("parent",lineage.parent)
        add("sibling",lineage.sibling)
    add("narrow",narrow)
    add("third",third)
    order=list(policies)
    Random(seed*524287+i).shuffle(order)
    observations={k:[] for k in policies}
    complete=[]
    for id in panel:
        for k,actor in policies.items():
            observations[k].append(emit(complete,"whole_"+k,id,arena.session(id,actor).finish()))
    choice=select({k:tuple(p.result for p in v) for k,v in observations.items()},
                  {k:sum(len(p.trace) for p in v) for k,v in observations.items()},tuple(order))
    role=choice["role"]
    actor=policies[role]
    testimony=[e for e in complete if e["role"]=="whole_"+role]
    if role in ("draft","draft_ungated"):
        sibling=policies.get("draft_ungated" if role=="draft" else "draft")
        links[actor]=link_from(actor,current,sibling,(i,role),testimony)
    elif role in ("narrow","sibling"):
        links[actor]=link_from(actor,lineage.parent,current,(i,role),testimony)
    elif role=="third":
        links[actor]=link_from(actor,current,None,(i,role),testimony)
    return dict(generic=generic,review=review,extra=extra,
                narrowed=asdict(why) if why is not None else None,
                third_support=support if support is None else dict(
                    support=support["support"],actions=support["actions"],
                    scope=asdict(support["scope"]) if support["scope"] else None),
                actors={k:asdict(v) for k,v in policies.items()},choice=choice,complete=complete,
                lineage=asdict(lineage) if lineage is not None else None),actor


def life(seed):
    arena=Arena(seed)
    starting,base,connection,mem=enrol(arena,seed,C)
    totals={a:Counter() for a in ("enrol",*C["arms"])}
    history,held=[],{}

    def tally(w,events):
        for e in events:
            if e["kind"]=="run":
                totals[w][e["role"]]+=1
                totals[w]["steps"]+=len(e["trace"])
                totals[w]["executions"]+=1

    for v in starting:
        tally("enrol",v["record"]["feedback"]["events"])
    if base is not None:
        arms=C["arms"]
        active={a:base for a in arms}
        notebooks={a:{p:deepcopy(m) for p,m in mem.items()} for a in arms}
        links={a:{base:connection} for a in arms}
        n=C["discovery_ordinary"]+C["batches"]*C["ordinary_per_batch"]

        def hold(i):
            sectors={}
            for j,zone in enumerate(C["held_regions"]):
                ids=arena.allocate(100000+i*1000+j*100,C["held_each"],zone)
                sectors[zone]={}
                for a in arms:
                    rows=[]
                    for id in ids:
                        emit(rows,"held",id,arena.session(id,active[a]).finish())
                    tally(a,rows)
                    sectors[zone][a]=rows
            held[i]=sectors

        hold(0)
        for i,zone in enumerate(C["regions"]):
            roots=arena.allocate((10+i)*1000,n,zone)
            panel=arena.allocate((10+i)*1000+100,C["panel"],zone)
            group={}
            for a in arms:
                h,p=follow(arena,roots,panel,active[a],links[a],notebooks[a],a,seed,i,C)
                active[a]=p
                for e in (h["generic"]["events"],h["review"],h["extra"],h["complete"]):
                    tally(a,e)
                totals[a]["selected_"+h["choice"]["role"]]+=1
                group[a]=h
            history.append(dict(region=zone,arms=group))
            if i+1 in C["held_rounds"]:
                hold(i+1)
        final={a:asdict(p) for a,p in active.items()}
    else:
        final={}
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(dict(seed=seed,worlds=arena.archive(),enrol=starting,adopted=base is not None,
                           first_link=asdict(connection) if connection else None,
                           history=history,held=held,totals=totals,final=final),f,separators=(",",":"),allow_nan=False)
    return base is not None,totals


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    paths=[HERE/n for n in ("MODEL.md","contract.json","run_290.py","test_290.py")]
    paths += [V289/n for n in ("run_289.py","contract.json")]
    paths += [V288/n for n in ("run_288.py","contract.json")]
    paths += [V287/n for n in ("run_287.py","contract.json")]
    paths += [V286/n for n in ("run_286.py","contract.json","arena.py")]
    paths += [V284/"dispatch.py",PREV/"port.py"]
    paths += [REPO/"src"/p for p in ("rfl_third/__init__.py","rfl_retention/__init__.py",
              "rfl_whole_choice/__init__.py","rfl_directional/__init__.py","rfl_hypotheses/__init__.py",
              "rfl_decisions/__init__.py","rfl_practice/__init__.py","rfl_practice/loop.py")]
    pins={str(p.relative_to(REPO)):digest(p) for p in paths}
    started,ok=time.perf_counter(),1
    write(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),contract=C,inputs=pins))
    sums={a:Counter() for a in ("enrol",*C["arms"])}
    enrolled=[]
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed,(entered,totals) in zip(C["candidate_seeds"],pool.map(life,C["candidate_seeds"])):
                if entered:
                    enrolled.append(seed)
                for a,q in totals.items():
                    sums[a].update(q)
                print(seed,entered,[(q["steps"],q["selected_third"]) for q in totals.values()],flush=True)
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
