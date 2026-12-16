"""Actual new lives. Reuse the V286 physical port and its role-logging utilities."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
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
V286=HERE.parent/"contrastive_hypothesis_v286"
sys.path[:0]=[str(REPO/"src"),str(V286)]
from run_286 import Arena,write,emit,first_difference,tie_best,digest,PREV,V284
from rfl_hypotheses import draft,mark
from rfl_decisions import Contrast, Policy
from rfl_directional import choose, Ledger
from rfl_practice import relation

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
MODES={
    "joint":(False,"joint"),
    "direction_joint_questions":(True,"joint"),
    "direction_weighted_questions":(True,"weighted"),
    "direction_random_questions":(True,"random"),
}


def run_block(arena,roots,panel,policy,mem,mode,rng,limits):
    events,seen,touched,used=[],{},set(),set()

    def normal(id,handle=None):
        session=arena.session(id,policy) if handle is None else handle
        seen[id]=emit(events,"ordinary",id,session.finish())

    def ask(id,v,b,role,pred):
        events.append(dict(kind="ask",role=role,case=id,visit=asdict(v),other=b,
                           prediction=asdict(pred) if pred else None))

    def receive(id,v,b,role,forecast):
        r=seen[id]
        t=emit(events,role,id,arena.session(id,policy,(v.t,b)).finish())
        assert r.trace[:v.t]==t.trace[:v.t] and r.trace[v.t].at==v
        assert t.trace[v.t].at.x==v.x and t.trace[v.t].at.action==b!=v.action
        fact=Contrast(id,v,b,r.result,t.result)
        k=(v.t,v.action,b)
        answer=mem.admit(fact,forecast)
        touched.add(k)
        used.add(id)
        model=mem.theories[k][forecast.version] if forecast else None
        events.append(dict(kind="answer",role=role,data=asdict(fact),category=mark(fact),
                           likelihood=asdict(answer) if answer else None,
                           version_state=model.state if model else None))

    n=limits["discovery_ordinary"]
    for id in roots[:n]:
        normal(id)
    for _ in range(limits["diagnostic_limit"]):
        options=[(r,s.at,b) for r,run in seen.items() if r not in used and run.result!=3
                 for s in run.trace for b in range(4) if b!=s.at.action]
        if not options:
            break
        id,v,b=tie_best(options,lambda x:mem.novelty_rank(
            (x[1].t,x[1].action,x[2]),seen[x[0]].result),rng)
        ask(id,v,b,"diagnostic",None)
        receive(id,v,b,"diagnostic",None)

    places=Counter((s.at.t,s.at.action) for r in seen.values() for s in r.trace)
    focus=tuple(k for k in mem.preferred_cells() if places[k[:2]])
    if focus:
        cell=tie_best(focus,lambda k:places[k[:2]],rng)
    else:
        cell=tie_best(tuple((t,a,b) for t,a in sorted(places) for b in range(4) if a!=b),
                      mem.novelty_rank,rng)
    events.append(dict(kind="focus",cell=cell))
    tick,a,b=cell
    width=limits["ordinary_per_batch"]
    for j in range(limits["batches"]):
        made=mem.prepare(cell)
        if made:
            version,h=made
            events.append(dict(kind="hypothesis",cell=cell,version=version,idea=asdict(h)))
        handles,paused,eligible={},[],[]
        pool=roots[n+j*width:n+(j+1)*width]
        for id in pool:
            engine=arena.session(id,policy)
            paid,site=engine.pause(tick)
            handles[id]=engine
            paused.append(dict(case=id,paid=paid,visit=asdict(site) if site is not None else None))
            if site is not None and site.action==a:
                eligible.append((id,site))
        events.append(dict(kind="prefix_bank",batch=j,cell=cell,prefixes=paused))
        selection=choose(mem,cell,eligible,limits["practice_per_batch"],MODES[mode][1],rng)
        promises=[]
        for id,v in selection:
            pred=mem.predict(cell,v.x)
            promises.append((id,v,pred))
            ask(id,v,b,"rehearsal",pred)
        for id,engine in handles.items():
            normal(id,engine)
        for id,v,pred in promises:
            receive(id,v,b,"rehearsal",pred)

    change=draft(mem,policy,touched)
    reasons=None
    if change.theory is not None:
        v=mem.theories[change.cell][change.theory]
        reasons=dict(joint=v.joint,direction=v.direction,occurrence=v.occurrence,
                     directions=v.informative,counts=v.counts)
    rows=[]
    for id in panel:
        r=emit(events,"whole_current",id,arena.session(id,policy).finish())
        if change.full!=policy:
            q=emit(events,"whole_proposed",id,arena.session(id,change.full).finish())
            u=(emit(events,"whole_ungated",id,arena.session(id,change.ungated).finish())
               if change.ungated is not None else None)
            row=dict(current=r.result,proposed=q.result,ungated=u.result if u is not None else None,
                     first=first_difference(r,q),scope_changes=first_difference(q,u) if u is not None else None)
        else:
            row=dict(current=r.result,proposed=None,ungated=None,first=None,scope_changes=None)
        rows.append(dict(case=id,**row))
    gain=sum(row["proposed"] is not None and relation(row["current"],row["proposed"])==1 for row in rows)
    lost=sum(row["proposed"] is not None and bool(row["current"]&~row["proposed"]) for row in rows)
    return dict(draft=asdict(change),reasons=reasons,panel=rows,gains=gain,losses=lost,
                kept=gain>0 and lost==0,events=events),change.full


def life(seed):
    arena=Arena(seed)
    arms=C["arms"]
    actors={a:Policy() for a in arms}
    memories={a:{} for a in arms}
    totals={a:Counter() for a in arms}
    history,held=[],{}

    def count(a,entries):
        for e in entries:
            if e["kind"]=="run":
                totals[a][e["role"]]+=1
                totals[a]["steps"]+=len(e["trace"])
                totals[a]["executions"]+=1

    def hold(i):
        groups={}
        for j,zone in enumerate(C["held_regions"]):
            bank=arena.allocate(100000+i*1000+j*100,C["held_each"],zone)
            groups[zone]={}
            for a in arms:
                rows=[]
                for id in bank:
                    emit(rows,"held",id,arena.session(id,actors[a]).finish())
                count(a,rows)
                groups[zone][a]=rows
        held[i]=groups

    hold(0)
    n=C["discovery_ordinary"]+C["batches"]*C["ordinary_per_batch"]
    for i,reg in enumerate(C["regions"]):
        roots=arena.allocate(i*1000,n,reg)
        panel=arena.allocate(i*1000+100,C["panel"],reg)
        rows={}
        for a in arms:
            who=actors[a]
            if who not in memories[a]:
                memories[a][who]=Ledger(MODES[a][0])
            report,candidate=run_block(arena,roots,panel,who,memories[a][who],a,Random(seed*65537+i),C)
            count(a,report["events"])
            totals[a]["kept"]+=report["kept"]
            if report["kept"]:
                actors[a]=candidate
            rows[a]=report
        history.append(dict(region=reg,arms=rows))
        if i+1 in C["held_rounds"]:
            hold(i+1)
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(dict(seed=seed,worlds=arena.archive(),history=history,held=held,totals=totals,
                           final={a:asdict(p) for a,p in actors.items()}),f,separators=(",",":"),allow_nan=False)
    return totals


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    watched=[HERE/n for n in ("MODEL.md","contract.json","run_287.py","test_287.py")]
    watched += [REPO/"src"/n for n in ("rfl_directional/__init__.py","rfl_hypotheses/__init__.py",
        "rfl_decisions/__init__.py","rfl_practice/__init__.py","rfl_practice/loop.py")]
    watched += [V286/n for n in ("arena.py","run_286.py","contract.json")]
    watched += [PREV/"port.py",V284/"dispatch.py"]
    pins={str(p.relative_to(REPO)):digest(p) for p in watched}
    started,ok=time.perf_counter(),1
    write(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),contract=C,inputs=pins))
    sums={a:Counter() for a in C["arms"]}
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed,vals in zip(C["seeds"],pool.map(life,C["seeds"])):
                for a,v in vals.items():
                    sums[a].update(v)
                print(seed,[(x["steps"],x["kept"]) for x in vals.values()],flush=True)
        assert sum(v["steps"] for v in sums.values())<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        ok=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=ok,totals=sums,parameter_updates=0,
                                  elapsed=time.perf_counter()-started,
                                  utc=datetime.now(timezone.utc).isoformat(),
                                  unchanged=all(digest(REPO/p)==h for p,h in pins.items())))


if __name__=="__main__":
    main()
