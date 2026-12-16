"""Use actual reachable future-like decisions to allocate real feedback questions."""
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
V297=HERE.parent/"adaptive_inquiry_v297"
sys.path[:0]=[str(REPO/"src"),str(V297)]
from run_297 import (V296,StudyArena,compile_source,descriptor,digest,execute,historical,
                     offered,prefix_bits,roots,tally,whole,write)
from rfl_future_use import Site,pick
from rfl_inquiry import legal_feedback,plan
from rfl_scope_learning import Fact,OneTest,Scope,Scoped

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def capture(b,row):
    # This view has no episode goals, effects or other terminal label.
    return tuple(Site(s["at"]["t"],s["at"]["action"],tuple(s["at"]["x"]),prefix_bits(b,row,s["at"]["t"]))
                 for s in row["trace"])


def inquiry(arena,events,b,origin,seed,c):
    arms=c["arms"]
    old=Scope(origin,(),c["neighbors"]).keys()
    actual,rows,points,shapes={},{},{},{}
    for root in roots(arena,310000,c["zones"],c["question_each"]):
        q=execute(arena,events,root,b,"ordinary_basis")
        actual[root]=q
        rows[root],new=offered(b,q)
        points.update(new)
    for root in roots(arena,311000,c["zones"],c["footprint_each"]):
        q=execute(arena,events,root,b,"ordinary_footprint")
        shapes[root]=capture(b,q)
    pool=[r for r,v in rows.items() if any(q.loss_proximity>0 or q.context.key in old for q in v)]
    Random(seed*7669).shuffle(pool)
    count=min(len(pool),c["extra_max"])
    events.append(dict(kind="budget",roots=tuple(pool),footprint=tuple(shapes),count=count))
    record={a:[] for a in arms}
    left={a:list(pool) for a in arms}
    for j in range(count):
        for a in arms:
            book=Scope(origin,tuple(record[a]),c["neighbors"])
            if a=="reuse":
                q,which,read=pick(left[a],book,rows,points,shapes,seed,j,count,c["window_roots"])
                read["local_context"]=asdict(read["local_context"])
            else:
                mode="adaptive" if a=="local" else "alternating"
                q,which,read=plan(left[a],book,rows,points,mode,seed,j,count,c["window_roots"])
            x,k=q.root,q.context.key
            e=dict(kind="inquiry",arm=a,case=x,slot=j,family=which,context=asdict(q.context),
                   nominal=q.nominal,read=read)
            events.append(e)
            left[a].remove(x)
            test=OneTest(b.anchor,b.moves,b,k)
            observed=execute(arena,events,x,test,"paired_test",a)
            before=actual[x]
            t=k.t
            assert before["trace"][:t]==observed["trace"][:t]
            assert tuple(observed["trace"][t]["at"]["x"])==q.context.x
            assert observed["trace"][t]["at"]["action"]==k.try_
            f=Fact(x,q.context,before["result"],observed["result"],False)
            assert f.state in legal_feedback(q.nominal)
            record[a].append(f)
            events.append(dict(kind="actual",arm=a,case=x,family=which,evidence=asdict(f),sign=f.state))
    return {a:Scoped(b.anchor,b.moves,b,Scope(origin,tuple(record[a]),c["neighbors"])) for a in arms}


def study(arena,seed,i,source,c):
    a,b,m,origin=compile_source(source,c["neighbors"])
    initial=Scoped(b.anchor,b.moves,b,Scope(origin,(),c["neighbors"]))
    events=[]
    new=inquiry(arena,events,b,origin,seed,c)
    panel=roots(arena,320000,c["zones"],c["whole_each"])
    normal=roots(arena,330000,c["zones"],c["future_each"])
    again=roots(arena,340000,c["zones"],c["recheck_each"])
    held=roots(arena,350000,c["zones"],c["held_each"])
    final={}
    for arm in c["arms"]:
        p=whole(arena,events,arm,dict(current=a,basis=b,original=m,source_scope=initial,learned=new[arm]),
                panel,seed,"whole")
        for r in normal:
            execute(arena,events,r,p,"ordinary_after",arm)
        final[arm]=whole(arena,events,arm,dict(current=p,prior=a,basis=b),again,seed,"recheck")
    for r in held:
        for name,actor in (("prior",a),("basis",b),("original",m),("source_scope",initial)):
            execute(arena,events,r,actor,"held_"+name)
        for arm in c["arms"]:
            execute(arena,events,r,new[arm],"held_proposal",arm)
            execute(arena,events,r,final[arm],"held_live",arm)
    return dict(seed=seed,source=i,events=events,final={k:descriptor(v) for k,v in final.items()},totals=tally(events))


def life(q):
    i,s,src=q
    a=StudyArena(s)
    r=study(a,s,i,src,C)
    r["worlds"]=a.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(r,f,separators=(",",":"),allow_nan=False)
    return r["totals"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    src,files,oldpins=historical(C)
    for d,n in ((HERE,298),(V297,297),(V296,296)):
        files.extend(d/k for k in ("MODEL.md","contract.json",f"run_{n}.py",f"test_{n}.py"))
    files.extend(REPO/"src"/k/"__init__.py" for k in ("rfl_scope_learning","rfl_inquiry","rfl_future_use"))
    pins={k:digest(REPO/k) for k in oldpins}
    assert pins==oldpins
    pins.update((str(x.relative_to(REPO)),digest(x)) for x in files)
    jobs=[(i,C["seed_start"]+i*C["repeats"]+j,x) for i,x in enumerate(src) for j in range(C["repeats"])]
    write(OUT/"start.json",dict(contract=C,sources=src,inputs=pins,utc=datetime.now(timezone.utc).isoformat()))
    t,code=time.perf_counter(),1
    totals=Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,seed,_),q in zip(jobs,pool.map(life,jobs),strict=True):
                totals.update(q)
                print(seed,q["executions"],q["steps"],flush=True)
        assert totals["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,parameter_updates=0,
              unchanged=all(digest(REPO/k)==v for k,v in pins.items()),elapsed=time.perf_counter()-t,
              utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
