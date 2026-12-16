"""Allocate each real experiment between expanding the hypothesis and checking its scope."""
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

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V296=HERE.parent/"validated_scope_v296"
sys.path[:0]=[str(REPO/"src"),str(V296)]
from run_296 import (StudyArena,compile_source,descriptor,digest,execute,historical,
    prefix_bits,roots,tally,whole,write)
from rfl_inquiry import Query,plan,legal_feedback
from rfl_scope_learning import Context,EditKey,Fact,OneTest,Scope,Scoped
from rfl_sequences import losses

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def offered(b,raw):
    misses=losses(raw)
    rows,positions=[],{}
    for t,step in enumerate(raw["trace"]):
        s=step["at"]
        x=tuple(s["x"])
        here=prefix_bits(b,raw,t)
        pending=[v-t for g,v in misses.items() if g&x[-1] and v>=t]
        risk=1/(1+min(pending)) if pending else 0.
        opts=tuple(Context(EditKey(t,s["action"],a),x,here) for a in range(4) if a!=s["action"])
        positions[raw["case"],t]=opts
        rows.extend(Query(raw["case"],q,raw["result"],risk) for q in opts)
    return tuple(rows),positions


def gather(arena,events,b,origin,seed,c):
    arms=c["arms"]
    frozen=Scope(origin,(),c["neighbors"])
    old_keys=frozen.keys()
    raw,rows,points={},{},{}
    for r in roots(arena,210000,c["zones"],c["ordinary_each"]):
        old=execute(arena,events,r,b,"ordinary_basis")
        raw[r]=old
        rows[r],site=offered(b,old)
        points.update(site)
    pool=[r for r,q in rows.items() if any(x.loss_proximity>0 or x.context.key in old_keys for x in q)]
    Random(seed*7669).shuffle(pool)
    count=min(c["extra_max"],len(pool))
    events.append(dict(kind="budget",roots=tuple(pool),count=count))
    memory={a:[] for a in arms}
    remaining={a:list(pool) for a in arms}
    for i in range(count):
        for a in arms:
            past=memory[a]
            book=Scope(origin,tuple(past),c["neighbors"])
            order=remaining[a]
            q,family,image=plan(order,book,rows,points,a,seed,i,count,c["window_roots"])
            without=None
            if a=="adaptive" and past:
                before=Scope(origin,tuple(past[:-1]),c["neighbors"])
                remade,kind,_=plan(order,before,rows,points,a,seed,i,count,c["window_roots"])
                without=dict(case=remade.root,context=asdict(remade.context),family=kind,
                             removed=past[-1].root,sign=past[-1].state)
            x,k=q.root,q.context.key
            events.append(dict(kind="inquiry",arm=a,case=x,slot=i,context=asdict(q.context),
                               family=family,read=image,nominal=q.nominal,without_recent=without))
            order.remove(x)
            trial=OneTest(b.anchor,b.moves,b,k)
            changed=execute(arena,events,x,trial,"paired_test",a)
            old=raw[x]
            assert old["trace"][:k.t]==changed["trace"][:k.t]
            at=changed["trace"][k.t]["at"]
            assert tuple(at["x"])==q.context.x and at["action"]==k.try_
            fact=Fact(x,q.context,old["result"],changed["result"],False)
            assert fact.state in legal_feedback(q.nominal)
            past.append(fact)
            events.append(dict(kind="actual",arm=a,case=x,family=family,evidence=asdict(fact),sign=fact.state))
    return {a:Scoped(b.anchor,b.moves,b,Scope(origin,tuple(memory[a]),c["neighbors"])) for a in arms}


def study(arena,seed,i,source,c):
    a,b,m,origin=compile_source(source,c["neighbors"])
    reference=Scoped(b.anchor,b.moves,b,Scope(origin,(),c["neighbors"]))
    events=[]
    drafts=gather(arena,events,b,origin,seed,c)
    panel=roots(arena,220000,c["zones"],c["whole_each"])
    future=roots(arena,230000,c["zones"],c["future_each"])
    again=roots(arena,240000,c["zones"],c["recheck_each"])
    blind=roots(arena,250000,c["zones"],c["held_each"])
    kept={}
    for arm in c["arms"]:
        now=whole(arena,events,arm,dict(current=a,basis=b,original=m,source_scope=reference,learned=drafts[arm]),
                  panel,seed,"whole")
        for r in future:
            execute(arena,events,r,now,"ordinary_after",arm)
        kept[arm]=whole(arena,events,arm,dict(current=now,prior=a,basis=b),again,seed,"recheck")
    for r in blind:
        for label,actor in (("prior",a),("basis",b),("original",m),("source_scope",reference)):
            execute(arena,events,r,actor,"held_"+label)
        for arm in c["arms"]:
            execute(arena,events,r,drafts[arm],"held_proposal",arm)
            execute(arena,events,r,kept[arm],"held_live",arm)
    return dict(seed=seed,source=i,events=events,final={a:descriptor(p) for a,p in kept.items()},totals=tally(events))


def life(job):
    i,s,x=job
    arena=StudyArena(s)
    r=study(arena,s,i,x,C)
    r["worlds"]=arena.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(r,f,separators=(",",":"),allow_nan=False)
    return r["totals"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    src,paths,oldpins=historical(C)
    for d,n in ((HERE,"297"),(V296,"296")):
        paths.extend(d/x for x in ("MODEL.md","contract.json",f"run_{n}.py",f"test_{n}.py"))
    paths.extend(REPO/"src"/x/"__init__.py" for x in ("rfl_inquiry","rfl_scope_learning"))
    pins={p:digest(REPO/p) for p in oldpins}
    assert pins==oldpins
    pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
    jobs=[(i,C["seed_start"]+i*C["repeats"]+j,x) for i,x in enumerate(src) for j in range(C["repeats"])]
    write(OUT/"start.json",dict(contract=C,sources=src,inputs=pins,utc=datetime.now(timezone.utc).isoformat()))
    now,code=time.perf_counter(),1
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
              unchanged=all(digest(REPO/p)==h for p,h in pins.items()),elapsed=time.perf_counter()-now,
              utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
