"""Run new applicability questions on the actual receiving program before keeping it."""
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
V295=HERE.parent/"repositioned_trials_v295"
sys.path[:0]=[str(REPO/"src"),str(V295)]
from run_295 import (StudyArena,digest,execute,restore,describe as prev_description,roots,tally,write)
from run_294 import fired,to_fact
from rfl_applicability import Applicable,Memory
from rfl_reposition import Experience,Mended
from rfl_retention import select
from rfl_scope_learning import Context,EditKey,Fact,OneTest,Scope,Scoped
from rfl_sequences import losses

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def descriptor(a):
    if isinstance(a,Scoped):
        return dict(kind="scoped",base=prev_description(a.backbone),
                    origin=len(a.notes.origin),
                    destination=[(f.root,asdict(f.context.key),f.state) for f in a.notes.destination])
    return prev_description(a)


def prefix_bits(a,raw,t):
    return tuple(int(m.tick<t and fired(a.anchor,m,raw)) for m in a.moves)


def compile_source(s,n):
    prior,a=restore(s["history"],n)
    base=tuple(map(to_fact,s["receipts"]))
    b=Applicable(a.anchor,a.moves,"factorized",Memory.from_trials(prior+base,n),3)
    x,o=[],[]
    for r in s["origin"]:
        q=r["evidence"]
        e=Experience(q["root"],q["tick"],q["goal"],tuple(q["state"]),q["incumbent"],
                     q["action"],tuple(q["reference"]),q["choice"])
        assert e.supported==r["positive"]
        x.append(e)
        k=EditKey(e.tick,e.incumbent,e.action)
        o.append(Fact(e.root,Context(k,e.state,tuple(r["lineage"])),e.reference[0],e.choice,e.supported))
    m=Mended(a.anchor,a.moves,b,tuple(x))
    return a,b,m,tuple(o)


def historical(c):
    old=V295/"run1"
    index=V295/"analysis1/summary.json"
    proof=V295/"audit_launch1/exit.json"
    assert json.loads(proof.read_bytes())["code"]==json.loads((old/"exit.json").read_bytes())["code"]==0
    prior=json.loads((old/"start.json").read_bytes())
    family=json.loads(index.read_bytes())["seeds"]
    paths=[proof,index,old/"start.json",old/"exit.json"]
    catalog=[]
    used=[]
    for row in family:
        if not any(w["arm"]=="feedback_place" for w in row["witnesses"]):
            continue
        s=row["seed"]
        path=old/"data"/f"{s}.json.gz"
        paths.append(path)
        with gzip.open(path,"rt",encoding="utf8") as f:
            z=json.load(f)
        assert z["seed"]==s and z["history"]==row["history"]
        h=prior["sources"][z["history"]]
        _,a=restore(h,c["neighbors"])
        groups=[]
        receipts=[]
        lookup={}
        expected=None
        for q in z["events"]:
            k=q["kind"]
            if k=="candidates":
                if q["arm"]=="feedback_place" and q["phase"]=="whole":
                    expected=q["definitions"]["proposal"]
                    break
                continue
            if k=="run":
                lookup[q["arm"],q["role"],q["case"]]=q
            elif k=="comparison":
                receipts.append(q["fact"])
            elif k=="received" and q["arm"]=="feedback_place":
                x=q["case"]
                e=q["evidence"]
                t=e["tick"]
                live=lookup["shared","ordinary_reuse",x]
                actual=lookup["feedback_place","physical_try",x]
                assert live["trace"][:t]==actual["trace"][:t]
                assert live["result"]==e["reference"][0] and actual["result"]==e["choice"]
                groups.append(dict(evidence=e,positive=q["supported"],lineage=prefix_bits(a,live,t)))
        src=dict(source=s,history=h,receipts=receipts,origin=groups)
        _,_,m,p=compile_source(src,c["neighbors"])
        assert json.loads(json.dumps(prev_description(m)))==expected and any(r.valid_source for r in p)
        used.append(row["history"])
        catalog.append(src)
    assert len(catalog)==c["expected_sources"]
    assert len(set(used))==len(prior["sources"])
    return catalog,paths,prior["inputs"]


def question_sets(b,view,keys):
    old,other=[],[]
    fail=losses(view)
    for i,s in enumerate(view["trace"]):
        v=s["at"]
        x=tuple(v["x"])
        before=v["action"]
        prefix=prefix_bits(b,view,i)
        soon=[last for g,last in fail.items() if x[-1]&g and i<=last]
        for a in range(4):
            if a==before:
                continue
            k=EditKey(i,before,a)
            ctx=Context(k,x,prefix)
            if k in keys:
                old.append((ctx,0.))
            elif soon:
                other.append((ctx,1/(1+min(soon)-i)))
    return old,other


def ask(pool,scope,mode,seed,slot):
    entries=[(root,ctx,risk) for root,options in pool for ctx,risk in options]
    rand=Random(seed*96557+slot*1229)
    tags=[rand.random() for _ in entries]
    unconditioned=max(range(len(tags)),key=tags.__getitem__)
    if mode=="transfer_uniform":
        i=unconditioned
    else:
        ranks=[]
        for j,(_,q,failure) in enumerate(entries):
            b=scope.consult(q)
            ranks.append((b.information,-b.size,failure,tags[j]))
        i=max(range(len(ranks)),key=ranks.__getitem__)
    r,q,_=entries[i]
    gap=entries[unconditioned]
    return r,q,scope.consult(q),dict(case=gap[0],context=asdict(gap[1]))


def gather(arena,events,b,origin,seed,c):
    arms=c["arms"]
    known=Scope(origin,(),c["neighbors"])
    possible=known.keys()
    decks={a:{} for a in arms}
    raw={}
    for root in roots(arena,110000,c["zones"],c["ordinary_each"]):
        r=execute(arena,events,root,b,"ordinary_basis")
        raw[root]=r
        repeated,fresh=question_sets(b,r,possible)
        if repeated:
            for a in arms[1:]:
                decks[a][root]=repeated
        if fresh:
            decks[arms[0]][root]=fresh
    order=list(raw)
    Random(seed*7669).shuffle(order)
    rosters={a:[r for r in order if r in decks[a]] for a in arms}
    count=min(c["extra_max"],*(len(v) for v in rosters.values()))
    events.append(dict(kind="allocation",frames=len(raw),count=count,available=rosters))
    destinations={a:[] for a in arms}
    for slot in range(count):
        for a in arms:
            book=Scope(origin,tuple(destinations[a]),c["neighbors"])
            offered=rosters[a][:c["window_roots"]]
            x,ctx,read,off=ask([(r,decks[a][r]) for r in offered],book,a,seed,slot)
            events.append(dict(kind="question",arm=a,case=x,slot=slot,positions=offered,context=asdict(ctx),
                               before=asdict(read),information=read.information,without_directing=off))
            rosters[a].remove(x)
            p=OneTest(b.anchor,b.moves,b,ctx.key)
            new=execute(arena,events,x,p,"paired_test",a)
            old=raw[x]
            t=ctx.key.t
            assert old["trace"][:t]==new["trace"][:t]
            assert new["trace"][t]["at"]["action"]==ctx.key.try_
            assert tuple(new["trace"][t]["at"]["x"])==ctx.x
            f=Fact(x,ctx,old["result"],new["result"],False)
            destinations[a].append(f)
            events.append(dict(kind="feedback",arm=a,case=x,fact=asdict(f),effect=f.state))
    return {a:Scoped(b.anchor,b.moves,b,Scope(origin,tuple(destinations[a]),c["neighbors"])) for a in arms}


def whole(arena,events,arm,programs,starts,seed,phase):
    alternatives={}
    for role,p in programs.items():
        if p not in alternatives.values():
            alternatives[role]=p
    events.append(dict(kind="programs",arm=arm,phase=phase,roles={k:descriptor(p) for k,p in alternatives.items()}))
    results,steps={k:[] for k in alternatives},{k:0 for k in alternatives}
    for root in starts:
        for role,p in alternatives.items():
            r=execute(arena,events,root,p,phase+"_"+role,arm)
            results[role].append(r["result"])
            steps[role]+=len(r["trace"])
    order=list(alternatives)
    Random(seed*7919+len(phase)).shuffle(order)
    q=select({k:tuple(v) for k,v in results.items()},steps,tuple(order))
    events.append(dict(kind="selection",phase=phase,arm=arm,choice=q))
    return alternatives[q["role"]]


def study(arena,seed,i,source,c):
    a,b,m,origin=compile_source(source,c["neighbors"])
    base_scope=Scoped(b.anchor,b.moves,b,Scope(origin,(),c["neighbors"]))
    events=[]
    candidates=gather(arena,events,b,origin,seed,c)
    whole_roots=roots(arena,120000,c["zones"],c["whole_each"])
    future=roots(arena,130000,c["zones"],c["future_each"])
    again=roots(arena,140000,c["zones"],c["recheck_each"])
    held=roots(arena,150000,c["zones"],c["held_each"])
    active={}
    for arm in c["arms"]:
        p=whole(arena,events,arm,dict(current=a,basis=b,original=m,source_scope=base_scope,learned=candidates[arm]),
                whole_roots,seed,"whole")
        for x in future:
            execute(arena,events,x,p,"ordinary_after",arm)
        active[arm]=whole(arena,events,arm,dict(current=p,prior=a,basis=b),again,seed,"recheck")
    for x in held:
        for role,p in (("prior",a),("basis",b),("original",m),("source_scope",base_scope)):
            execute(arena,events,x,p,"held_"+role)
        for arm in c["arms"]:
            execute(arena,events,x,candidates[arm],"held_proposal",arm)
            execute(arena,events,x,active[arm],"held_live",arm)
    return dict(seed=seed,source=i,events=events,final={a:descriptor(x) for a,x in active.items()},totals=tally(events))


def life(task):
    i,seed,source=task
    a=StudyArena(seed)
    result=study(a,seed,i,source,C)
    result["worlds"]=a.archive()
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(result,f,separators=(",",":"),allow_nan=False)
    return result["totals"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    sources,paths,old_pins=historical(C)
    paths.extend(HERE/n for n in ("MODEL.md","contract.json","run_296.py","test_296.py"))
    paths.append(REPO/"src/rfl_scope_learning/__init__.py")
    pins={p:digest(REPO/p) for p in old_pins}
    assert pins==old_pins
    pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
    jobs=[(i,C["seed_start"]+i*C["repeats"]+j,x) for i,x in enumerate(sources) for j in range(C["repeats"])]
    write(OUT/"start.json",dict(contract=C,sources=sources,inputs=pins,utc=datetime.now(timezone.utc).isoformat()))
    t,code=time.perf_counter(),1
    totals=Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,seed,_),n in zip(jobs,pool.map(life,jobs),strict=True):
                totals.update(n)
                print(seed,n["executions"],n["steps"],flush=True)
        assert totals["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,parameter_updates=0,
              unchanged=all(digest(REPO/p)==h for p,h in pins.items()),elapsed=time.perf_counter()-t,
              utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
