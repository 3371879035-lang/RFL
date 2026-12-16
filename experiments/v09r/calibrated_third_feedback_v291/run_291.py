"""Fixed-weight feedback: terminal observation arbitrates two prior readings."""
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
V290=HERE.parent/"third_action_feedback_v290"
sys.path[:0]=[str(REPO/"src"),str(V290)]
from run_290 import (enrol,practice,Arena,Ledger,Policy,emit,write,digest,
    actual_visit,link_from,V289,V288,V287,V286,V284,PREV,run_block)
from rfl_retention import Pair,query_priority,select
from rfl_third import Trio,narrow_policy,prepare_third
from rfl_calibration import Notebook,choose

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def archive(book,generic,review,t):
    after={}
    for e in generic:
        if e["kind"]=="ask":
            after[e["case"]]=e["visit"]["t"]
        elif e["kind"]=="run":
            start=-1 if e["role"]=="ordinary" else after[e["case"]]
            book.receive(e,start)
    for e in review:
        if e["kind"]=="run":
            book.receive(e,t if e["role"]=="review_parent" else -1)


def additional(arena,current,link,generic,review,pairs,book,arm,seed,i,c):
    live={e["case"]:e for e in review if e.get("role")=="ordinary_review"}
    parent={e["case"]:e for e in review if e.get("role")=="review_parent"}
    t=link.tick
    archive(book,generic,review,t)
    events,trios=[],[]
    root_rng=Random(seed*209759+i)
    action_rng=Random(seed*466153+i)
    for _ in range(c["extra_trials"]):
        used={q.pair.case for q in trios}
        dual=[q for q in pairs if q.live_result!=3 and q.parent_result!=3 and q.case not in used]
        if dual:
            old=root_rng.choice(dual)
            id=old.case
            actions=tuple(a for a in range(4) if a not in (old.live.action,old.parent.action))
            preds=book.predict(id,old.live.x,actions,c["neighbors"])
            plan=choose(preds,old.live_result,old.parent_result,book,arm,action_rng.random(),action_rng.random())
            a=plan["selected"]
            events.append(dict(kind="third_question",case=id,live=old.live_result,parent=old.parent_result,
                               eligible=tuple(q.case for q in dual),selected=a,proposals=preds,plan=plan))
            new=emit(events,"third_replay",id,arena.session(id,current,override=(t,a)).finish())
            raw=events[-1]
            assert live[id]["trace"][:t]==raw["trace"][:t]==parent[id]["trace"][:t]
            assert new.trace[t].at.x==old.live.x and new.trace[t].at.action==a
            result=Trio(old,new.trace[t].at,new.result)
            trios.append(result)
            revision=book.observe(preds[a],new.result,id,a)
            events.append(dict(kind="third_answer",data=asdict(result),improves_both=result.improves_both,
                               trust=revision))
            book.receive(raw,t)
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
        events.append(dict(kind="extra_parent_question",case=id,at=asdict(v),ordinary_result=r,ranks=scores))
        p=emit(events,"extra_parent",id,arena.session(id,link.parent).finish())
        raw=events[-1]
        assert live[id]["trace"][:t]==raw["trace"][:t] and p.trace[t].at.x==v.x
        fact=Pair(id,v,p.trace[t].at,r,p.result)
        pairs.append(fact)
        parent[id]=raw
        events.append(dict(kind="extra_parent_answer",data=asdict(fact)))
        book.receive(raw,t)
    return events,trios


def follow(arena,roots,panel,current,links,notebooks,belief,arm,seed,i,c):
    lineage=links.get(current)
    history=notebooks.setdefault(current,Ledger(True))
    b=c["ordinary_generic_batches_if_review"] if lineage is not None else c["batches"]
    n=c["discovery_ordinary"]+b*c["ordinary_per_batch"]
    generic,draft=run_block(arena,roots[:n],(),current,history,c["intake"],
                              Random(seed*65537+10+i),dict(c,batches=b))
    review,extra,pairs,trios=[],[],[],[]
    narrow,why,third,support,odds=None,None,None,None,None
    if lineage is not None:
        review,pairs=practice(arena,roots[n:],current,lineage,"uniform_failed_context",Random(seed*131071+i),c)
        book=belief.setdefault((current,lineage.parent),Notebook())
        before=book.log_odds
        extra,trios=additional(arena,current,lineage,generic["events"],review,pairs,book,arm,seed,i,c)
        odds=dict(before=before,after=book.log_odds,n=len(book.reports),edges=len(book.edges))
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
    evaluation=[]
    for id in panel:
        for k,actor in policies.items():
            observations[k].append(emit(evaluation,"whole_"+k,id,arena.session(id,actor).finish()))
    choice=select({k:tuple(x.result for x in v) for k,v in observations.items()},
                  {k:sum(len(x.trace) for x in v) for k,v in observations.items()},tuple(order))
    role=choice["role"]
    actor=policies[role]
    receipts=[e for e in evaluation if e["role"]=="whole_"+role]
    if role in ("draft","draft_ungated"):
        sibling=policies.get("draft_ungated" if role=="draft" else "draft")
        links[actor]=link_from(actor,current,sibling,(i,role),receipts)
    elif role in ("narrow","sibling"):
        links[actor]=link_from(actor,lineage.parent,current,(i,role),receipts)
    elif role=="third":
        links[actor]=link_from(actor,current,None,(i,role),receipts)
    return dict(generic=generic,review=review,extra=extra,trust=odds,
                narrowed=asdict(why) if why is not None else None,
                third_support=support if support is None else dict(
                    support=support["support"],actions=support["actions"],
                    scope=asdict(support["scope"]) if support["scope"] else None),
                actors={k:asdict(v) for k,v in policies.items()},choice=choice,complete=evaluation,
                lineage=asdict(lineage) if lineage is not None else None),actor


def life(seed):
    arena=Arena(seed)
    initial,base,link,notes=enrol(arena,seed,C)
    totals={a:Counter() for a in ("enrol",*C["arms"])}
    history,held=[],{}

    def tally(a,journal):
        for e in journal:
            if e["kind"]=="run":
                totals[a][e["role"]]+=1
                totals[a]["executions"]+=1
                totals[a]["steps"]+=len(e["trace"])

    for row in initial:
        tally("enrol",row["record"]["feedback"]["events"])
    if base is not None:
        arms=C["arms"]
        actors={a:base for a in arms}
        links={a:{base:link} for a in arms}
        libraries={a:{p:deepcopy(m) for p,m in notes.items()} for a in arms}
        beliefs={a:{} for a in arms}
        n=C["discovery_ordinary"]+C["batches"]*C["ordinary_per_batch"]

        def hold(k):
            regions={}
            for j,reg in enumerate(C["held_regions"]):
                ids=arena.allocate(100000+k*1000+j*100,C["held_each"],reg)
                rows={}
                for a in arms:
                    batch=[]
                    for id in ids:
                        emit(batch,"held",id,arena.session(id,actors[a]).finish())
                    tally(a,batch)
                    rows[a]=batch
                regions[reg]=rows
            held[k]=regions

        hold(0)
        for i,reg in enumerate(C["regions"]):
            offset=(10+i)*1000
            roots=arena.allocate(offset,n,reg)
            panel=arena.allocate(offset+100,C["panel"],reg)
            rows={}
            for a in arms:
                data,p=follow(arena,roots,panel,actors[a],links[a],libraries[a],beliefs[a],a,seed,i,C)
                actors[a]=p
                for j in (data["generic"]["events"],data["review"],data["extra"],data["complete"]):
                    tally(a,j)
                totals[a]["selected_"+data["choice"]["role"]]+=1
                rows[a]=data
            history.append(dict(region=reg,arms=rows))
            if i+1 in C["held_rounds"]:
                hold(i+1)
        final={a:asdict(p) for a,p in actors.items()}
    else:
        final={}
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(dict(seed=seed,worlds=arena.archive(),enrol=initial,adopted=base is not None,
                           first_link=asdict(link) if link else None,history=history,held=held,
                           totals=totals,final=final),f,separators=(",",":"),allow_nan=False)
    return base is not None,totals


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    files=[HERE/n for n in ("MODEL.md","contract.json","run_291.py","test_291.py")]
    for p in (V290,V289,V288,V287,V286):
        files += [p/"contract.json",p/("run_"+p.name.rsplit("_v",1)[1]+".py")]
    files += [V284/"dispatch.py",V286/"arena.py",PREV/"port.py"]
    files += [REPO/"src"/p for p in ("rfl_calibration/__init__.py","rfl_third/__init__.py",
        "rfl_retention/__init__.py","rfl_whole_choice/__init__.py","rfl_directional/__init__.py",
        "rfl_hypotheses/__init__.py","rfl_decisions/__init__.py","rfl_practice/__init__.py","rfl_practice/loop.py")]
    pins={str(p.relative_to(REPO)):digest(p) for p in files}
    began,status=time.perf_counter(),1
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
        status=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=status,totals=sums,parameter_updates=0,enrolled=enrolled,
                           utc=datetime.now(timezone.utc).isoformat(),elapsed=time.perf_counter()-began,
                           unchanged=all(digest(REPO/p)==h for p,h in pins.items())))


if __name__=="__main__":
    main()
