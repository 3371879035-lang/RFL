"""Keep the acting model fixed except for what its real inquiries teach it."""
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
V298=HERE.parent/"repeated_decisions_v298"
sys.path.insert(0,str(V298))
from run_298 import (StudyArena,capture,compile_source,descriptor,digest,execute,
                     historical,offered,roots,tally,whole,write)
from rfl_inquiry import legal_feedback
from rfl_query_forecast import Counts,Reply,pick
from rfl_scope_learning import Context,EditKey,Fact,OneTest,Scope,Scoped

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def signature(x):
    return Reply(x["nominal"],x["family"],EditKey(**x["key"]),x["sign"])


def background(sources,c):
    data=V298/"run1"
    old_start=data/"start.json"
    old_end=data/"exit.json"
    old_audit=V298/"audit_launch1/exit.json"
    paths=[old_start,old_end,old_audit]
    meta=json.loads(old_start.read_bytes())
    assert json.loads(old_end.read_bytes())["code"]==json.loads(old_audit.read_bytes())["code"]==0
    assert json.loads(json.dumps(sources))==meta["sources"]
    old=meta["contract"]
    replies=[]
    for j in range(len(sources)*old["repeats"]):
        s=old["seed_start"]+j
        path=data/"data"/f"{s}.json.gz"
        paths.append(path)
        with gzip.open(path,"rt",encoding="utf8") as f:
            log=json.load(f)
        i=j//old["repeats"]
        assert (log["seed"],log["source"])==(s,i)
        ancestor=sources[i]["history"]["seed"]
        done,asks,tests={}, {}, {}
        for e in log["events"]:
            r=e.get("role")
            x=e.get("case")
            if e["kind"]=="run" and r=="ordinary_basis":
                done[x]=e
            if e.get("arm")!="reuse":
                continue
            if e["kind"]=="inquiry":
                asks[x]=e
            elif e["kind"]=="run" and r=="paired_test":
                tests[x]=e
            elif e["kind"]=="actual":
                q=asks.pop(x)
                v=tests.pop(x)
                y=done[x]
                raw=e["evidence"]
                p=q["context"]
                k=EditKey(**p["key"])
                assert y["trace"][:k.t]==v["trace"][:k.t]
                assert y["trace"][k.t]["at"]["action"]==k.was
                assert v["trace"][k.t]["at"]["action"]==k.try_
                assert v["trace"][k.t]["at"]["x"]==p["x"]
                f=Fact(x,Context(k,tuple(p["x"]),tuple(p["lineage"])),y["result"],v["result"],False)
                assert json.loads(json.dumps(asdict(f)))==raw
                assert (f.nominal,f.state,q["family"])==(q["nominal"],e["sign"],e["family"])
                replies.append(dict(ancestor=ancestor,seed=s,case=x,nominal=f.nominal,
                                    family=q["family"],key=p["key"],sign=f.state))
        assert not asks and not tests
    assert len(replies)==c["historical_reply_count"]
    assert len({(r["seed"],r["case"]) for r in replies})==len(replies)
    return replies,paths


def book_excluding(replies,ancestor):
    return Counts(signature(r) for r in replies if r["ancestor"]!=ancestor)


def inquiry(arena,events,b,origin,seed,c,history):
    arms=c["arms"]
    old=Scope(origin,(),c["neighbors"]).keys()
    actual,rows,points,shapes={},{},{},{}
    for root in roots(arena,410000,c["zones"],c["question_each"]):
        q=execute(arena,events,root,b,"ordinary_basis")
        actual[root]=q
        rows[root],new=offered(b,q)
        points.update(new)
    for root in roots(arena,411000,c["zones"],c["footprint_each"]):
        q=execute(arena,events,root,b,"ordinary_footprint")
        shapes[root]=capture(b,q)
    pool=[r for r,v in rows.items() if any(q.loss_proximity>0 or q.context.key in old for q in v)]
    Random(seed*7669).shuffle(pool)
    count=min(len(pool),c["extra_max"])
    events.append(dict(kind="budget",roots=tuple(pool),footprint=tuple(shapes),count=count))
    record={a:[] for a in arms}
    recent={a:Counts() for a in arms}
    left={a:list(pool) for a in arms}
    for j in range(count):
        for a in arms:
            book=Scope(origin,tuple(record[a]),c["neighbors"])
            q,which,read=pick(left[a],book,rows,points,shapes,seed,j,c["window_roots"],
                              history,recent[a],a,c["prior_strength"])
            x,k=q.root,q.context.key
            events.append(dict(kind="inquiry",arm=a,case=x,slot=j,family=which,context=asdict(q.context),
                               nominal=q.nominal,read=read))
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
            recent[a].observe(Reply(q.nominal,which,k,f.state))
            events.append(dict(kind="actual",arm=a,case=x,family=which,evidence=asdict(f),sign=f.state))
    return {a:Scoped(b.anchor,b.moves,b,Scope(origin,tuple(record[a]),c["neighbors"])) for a in arms}


def study(arena,seed,i,source,c,history):
    a,b,m,origin=compile_source(source,c["neighbors"])
    initial=Scoped(b.anchor,b.moves,b,Scope(origin,(),c["neighbors"]))
    events=[]
    new=inquiry(arena,events,b,origin,seed,c,history)
    panel=roots(arena,420000,c["zones"],c["whole_each"])
    normal=roots(arena,430000,c["zones"],c["future_each"])
    again=roots(arena,440000,c["zones"],c["recheck_each"])
    held=roots(arena,450000,c["zones"],c["held_each"])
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


def life(job):
    i,s,src,history=job
    a=StudyArena(s)
    r=study(a,s,i,src,C,history)
    r["worlds"]=a.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(r,f,separators=(",",":"),allow_nan=False)
    return r["totals"]


def main():
    OUT.mkdir()
    now,code=time.perf_counter(),1
    pins={}
    totals=Counter()
    try:
        (OUT/"data").mkdir()
        src,paths,oldpins=historical(C)
        replies,old_raw=background(src,C)
        paths+=old_raw
        paths.extend(HERE/k for k in ("MODEL.md","contract.json","run_299.py","test_299.py"))
        paths.append(V298/"run_298.py")
        import run_297,run_296
        paths.extend(Path(m.__file__) for m in (run_297,run_296))
        paths.extend(REPO/"src"/k/"__init__.py" for k in
                     ("rfl_scope_learning","rfl_inquiry","rfl_future_use","rfl_query_forecast"))
        pins={k:digest(REPO/k) for k in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        histories={a:book_excluding(replies,a) for a in {x["history"]["seed"] for x in src}}
        jobs=[(i,C["seed_start"]+i*C["repeats"]+j,x,histories[x["history"]["seed"]])
              for i,x in enumerate(src) for j in range(C["repeats"])]
        write(OUT/"start.json",dict(contract=C,sources=src,background=replies,inputs=pins,
                                   utc=datetime.now(timezone.utc).isoformat()))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,seed,_,_),q in zip(jobs,pool.map(life,jobs),strict=True):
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
              unchanged=bool(pins) and all(digest(REPO/k)==v for k,v in pins.items()),
              elapsed=time.perf_counter()-now,utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
