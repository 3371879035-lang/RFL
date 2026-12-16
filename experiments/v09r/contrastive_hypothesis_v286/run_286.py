"""Native trial of same-question prospective hypothesis testing."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PREV = HERE.parent/"decision_point_feedback_v285"
V284 = HERE.parent/"portable_feedback_practice_v284"
sys.path[:0] = [str(REPO/"src"),str(PREV),str(V284),str(HERE)]

from arena import Arena
from rfl_decisions import Contrast, Policy
from rfl_practice import relation
from rfl_hypotheses import Notebook, select, draft, mark

C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"


def write(p,value):
    with p.open("x",encoding="utf8",newline="\n") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")


def emit(journal,role,case,run):
    journal.append(dict(kind="run",role=role,case=case,result=run.result,
                        trace=[asdict(s) for s in run.trace]))
    return run


def first_difference(a,b):
    return next((j for j,(x,y) in enumerate(zip(a.trace,b.trace)) if x.at.action!=y.at.action),None)


def tie_best(items,key,rng):
    choices = [(key(v),v) for v in items]
    optimum = max(a for a,_ in choices)
    return rng.choice([v for a,v in choices if a==optimum])


def block(arena,roots,panel,policy,mem,mode,rng,limits):
    events, seen, touched, used = [],{},set(),set()

    def normal(id,session=None):
        handle = arena.session(id,policy) if session is None else session
        seen[id] = emit(events,"ordinary",id,handle.finish())

    def ask(id,v,b,kind,pred):
        events.append(dict(kind="ask",role=kind,case=id,visit=asdict(v),other=b,
                           prediction=asdict(pred) if pred else None))

    def answer(id,v,b,role,pred):
        r = seen[id]
        t = emit(events,role,id,arena.session(id,policy,(v.t,b)).finish())
        assert r.trace[:v.t]==t.trace[:v.t]
        assert r.trace[v.t].at==v and t.trace[v.t].at.x==v.x and t.trace[v.t].at.action==b!=v.action
        f = Contrast(id,v,b,r.result,t.result)
        k = v.t,v.action,b
        advance = mem.admit(f,pred)
        touched.add(k)
        used.add(id)
        tr = mem.theories[k][pred.version] if pred else None
        events.append(dict(kind="answer",role=role,data=asdict(f),category=mark(f),
                           score_increment=advance,version_state=tr.state if tr else None,
                           version_score=tr.log_support if tr else None))

    def frontier():
        reachable = {(s.at.t,s.at.action) for r in seen.values() for s in r.trace}
        return tuple((t,a,b) for t,a in sorted(reachable) for b in range(4) if a!=b)

    def novelty():
        return tie_best(frontier(),mem.novelty_rank,rng)

    n = limits["discovery_ordinary"]
    for id in roots[:n]:
        normal(id)
    for _ in range(limits["diagnostic_limit"]):
        opts = [(id,s.at,b) for id,r in seen.items() if r.result!=3 and id not in used
                for s in r.trace for b in range(4) if s.at.action!=b]
        if not opts:
            break
        id,v,b = tie_best(opts,lambda x:mem.novelty_rank((x[1].t,x[1].action,x[2]),seen[x[0]].result),rng)
        ask(id,v,b,"diagnostic",None)
        answer(id,v,b,"diagnostic",None)

    if mode!="breadth":
        available = Counter((s.at.t,s.at.action) for r in seen.values() for s in r.trace)
        focus = tuple(k for k in mem.preferred_cells() if available[k[:2]])
        chosen = tie_best(focus,lambda k:available[k[:2]],rng) if focus else novelty()
        events.append(dict(kind="focus",cell=chosen))
    width = limits["ordinary_per_batch"]
    for j in range(limits["batches"]):
        k = novelty() if mode=="breadth" else chosen
        made = mem.prepare(k)
        if made:
            version,h = made
            events.append(dict(kind="hypothesis",cell=k,version=version,idea=asdict(h)))
        tick,a,b = k
        pool = roots[n+j*width:n+(j+1)*width]
        handles, paused, eligible = {},[],[]
        for id in pool:
            engine = arena.session(id,policy)
            paid, site = engine.pause(tick)
            handles[id] = engine
            paused.append(dict(case=id,paid=paid,visit=asdict(site) if site else None))
            if site is not None and site.action==a:
                eligible.append((id,site))
        events.append(dict(kind="prefix_bank",batch=j,cell=k,prefixes=paused))
        selected = select(mem,k,eligible,limits["practice_per_batch"],mode=="repeat_disagreement",rng)
        promised = []
        for id,v in selected:
            assertion = mem.predict(k,v.x)
            ask(id,v,b,"rehearsal",assertion)
            promised.append((id,v,assertion))
        for id,engine in handles.items():
            normal(id,engine)
        for id,v,assertion in promised:
            answer(id,v,b,"rehearsal",assertion)

    change = draft(mem,policy,touched)
    rows = []
    for id in panel:
        r = emit(events,"whole_current",id,arena.session(id,policy).finish())
        if change.full!=policy:
            q = emit(events,"whole_proposed",id,arena.session(id,change.full).finish())
            u = (emit(events,"whole_ungated",id,arena.session(id,change.ungated).finish())
                 if change.ungated is not None else None)
            row = dict(current=r.result,proposed=q.result,ungated=u.result if u else None,
                       first=first_difference(r,q),
                       scope_changes=first_difference(q,u) if u else None)
        else:
            row = dict(current=r.result,proposed=None,ungated=None,first=None,scope_changes=None)
        rows.append(dict(case=id,**row))
    gain = sum(row["proposed"] is not None and relation(row["current"],row["proposed"])==1 for row in rows)
    lost = sum(row["proposed"] is not None and bool(row["current"]&~row["proposed"]) for row in rows)
    return dict(draft=asdict(change),panel=rows,gains=gain,losses=lost,
                kept=gain>0 and lost==0,events=events),change.full


def life(seed):
    arena = Arena(seed)
    arms = C["arms"]
    actors = {a:Policy() for a in arms}
    memories = {a:{} for a in arms}
    totals = {a:Counter() for a in arms}
    history, held = [],{}

    def count(a,events):
        for e in events:
            if e["kind"]=="run":
                totals[a][e["role"]] += 1
                totals[a]["steps"] += len(e["trace"])
                totals[a]["executions"] += 1

    def hold(i):
        groups = {}
        for j,zone in enumerate(C["held_regions"]):
            bank = arena.allocate(100000+i*1000+j*100,C["held_each"],zone)
            groups[zone] = {}
            for a in arms:
                rows = []
                for id in bank:
                    emit(rows,"held",id,arena.session(id,actors[a]).finish())
                count(a,rows)
                groups[zone][a] = rows
        held[i] = groups

    hold(0)
    n = C["discovery_ordinary"]+C["batches"]*C["ordinary_per_batch"]
    for i,reg in enumerate(C["regions"]):
        roots = arena.allocate(i*1000,n,reg)
        panel = arena.allocate(i*1000+100,C["panel"],reg)
        rows = {}
        for a in arms:
            who = actors[a]
            if who not in memories[a]:
                memories[a][who] = Notebook()
            report, candidate = block(arena,roots,panel,who,memories[a][who],a,Random(seed*65537+i),C)
            count(a,report["events"])
            totals[a]["kept"] += report["kept"]
            if report["kept"]:
                actors[a] = candidate
            rows[a] = report
        history.append(dict(region=reg,arms=rows))
        if i+1 in C["held_rounds"]:
            hold(i+1)
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(dict(seed=seed,worlds=arena.archive(),history=history,held=held,totals=totals,
                           final={a:asdict(p) for a,p in actors.items()}),f,separators=(",",":"),allow_nan=False)
    return totals


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    watched = [HERE/n for n in ("MODEL.md","contract.json","arena.py","run_286.py","test_286.py")]
    watched += [REPO/"src"/n for n in ("rfl_hypotheses/__init__.py","rfl_decisions/__init__.py",
                                     "rfl_practice/__init__.py","rfl_practice/loop.py")]
    watched += [PREV/"port.py",V284/"dispatch.py"]
    pins = {str(p.relative_to(REPO)):digest(p) for p in watched}
    started, ok = time.perf_counter(),1
    write(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),contract=C,inputs=pins))
    sums = {a:Counter() for a in C["arms"]}
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed,vals in zip(C["seeds"],pool.map(life,C["seeds"])):
                for a,v in vals.items():
                    sums[a].update(v)
                print(seed,[(x["steps"],x["kept"]) for x in vals.values()],flush=True)
        assert sum(v["steps"] for v in sums.values())<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        ok = 0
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
