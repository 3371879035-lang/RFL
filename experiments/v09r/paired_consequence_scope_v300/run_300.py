"""One positive result is not a license to reuse; test rival explanations of scope."""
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
V299=HERE.parent/"calibrated_questions_v299"
sys.path.insert(0,str(V299))
from run_299 import (StudyArena,book_excluding,capture,compile_source,descriptor,digest,
                     execute,offered,roots,tally,write)
from run_298 import prefix_bits
from rfl_consequence_scope import BaselineVisit,ConsequenceActor,Head,Reference
from rfl_query_forecast import Counts,pick
from rfl_retention import select
from rfl_scope_learning import Context,EditKey,Fact,OneTest,Scope,Scoped

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def restore_fact(blob):
    p=blob["context"]
    return Fact(blob["root"],Context(EditKey(**p["key"]),tuple(p["x"]),tuple(p["lineage"])),
                blob["nominal"],blob["actual"],blob["valid_source"])


def paired(b,base,trial):
    trace=base["trace"]
    t=next((j for j,(v,w) in enumerate(zip(trace,trial["trace"]))
            if v["at"]["action"]!=w["at"]["action"]),None)
    if t is None:
        assert trace==trial["trace"] and base["result"]==trial["result"]
        return None
    p,q=trace[t]["at"],trial["trace"][t]["at"]
    assert trace[:t]==trial["trace"][:t] and p["x"]==q["x"] and base["case"]==trial["case"]
    k=EditKey(t,p["action"],q["action"])
    return Fact(base["case"],Context(k,tuple(p["x"]),prefix_bits(b,base,t)),base["result"],trial["result"],False)


def inputs(c):
    start=V299/"run1/start.json"
    end=V299/"run1/exit.json"
    audit=V299/"audit_launch1/exit.json"
    assert json.loads(end.read_bytes())["code"]==json.loads(audit.read_bytes())["code"]==0
    manifest=json.loads(start.read_bytes())
    rows,paths=[],[start,end,audit]
    sources=manifest["sources"]
    before=manifest["contract"]
    for i in range(c["life_count"]):
        seed=before["seed_start"]+i
        path=V299/"run1/data"/f"{seed}.json.gz"
        paths.append(path)
        with gzip.open(path,"rt",encoding="utf8") as f:
            raw=json.load(f)
        j=i//before["repeats"]
        assert (raw["seed"],raw["source"])==(seed,j)
        facts={}
        ordinary,tried={},{}
        for e in raw["events"]:
            if e["kind"]=="programs":
                break
            x=e.get("case")
            if e["kind"]=="run" and e["role"]=="ordinary_basis":
                ordinary[x]=e
            if e.get("arm")!="online":
                continue
            if e["kind"]=="run" and e["role"]=="paired_test":
                tried[x]=e
            if e["kind"]=="actual":
                s=restore_fact(e["evidence"])
                assert s.state==e["sign"] and not s.valid_source
                t=s.context.key.t
                a,b=ordinary[x],tried[x]
                assert a["trace"][:t]==b["trace"][:t] and s.root==x
                assert (a["result"],b["result"])==(s.nominal,s.actual)
                assert (a["trace"][t]["at"]["action"],b["trace"][t]["at"]["action"])==(
                        s.context.key.was,s.context.key.try_)
                assert tuple(b["trace"][t]["at"]["x"])==s.context.x
                facts[x]=e["evidence"]
        assert len(facts)==len(tried)==before["extra_max"]
        rows.append(dict(source=j,previous_seed=seed,earlier=tuple(facts.values())))
    return sources,rows,manifest["background"],paths,manifest["inputs"]


def describe(p):
    if isinstance(p,ConsequenceActor):
        space=list(p.head.models.items())
        return dict(kind="paired_consequence",basis=descriptor(p.backbone),
                    memory=[(f.root,asdict(f.context.key),f.nominal,f.actual) for f in p.notes.destination],
                    count=len(space),
                    explanations=[(asdict(k),[(asdict(a.cut),w) for a,w in zip(v.alternatives,v.weights) if a.cut])
                                  for k,v in space if len(v.alternatives)>1])
    return descriptor(p)


def whole(arena,events,arm,programs,starts,seed,phase):
    alternatives={}
    for k,p in programs.items():
        if p not in alternatives.values():
            alternatives[k]=p
    events.append(dict(kind="programs",arm=arm,phase=phase,roles={k:describe(p) for k,p in alternatives.items()}))
    results,steps={k:[] for k in alternatives},{k:0 for k in alternatives}
    for x in starts:
        for k,p in alternatives.items():
            r=execute(arena,events,x,p,phase+"_"+k,arm)
            results[k].append(r["result"])
            steps[k]+=len(r["trace"])
    order=list(alternatives)
    Random(seed*7919+len(phase)).shuffle(order)
    choice=select({k:tuple(v) for k,v in results.items()},steps,tuple(order))
    events.append(dict(kind="selection",phase=phase,arm=arm,choice=choice))
    return alternatives[choice["role"]]


def visit(b,raw):
    for e in raw["trace"]:
        s=e["at"]
        t=s["t"]
        yield BaselineVisit(raw["case"],t,s["action"],tuple(s["x"]),prefix_bits(b,raw,t),raw["result"])


def choose(schedule,remaining,scope,head,rows,points,footprint,seed,slot,c,history):
    q,family,old=pick(remaining,scope,rows,points,footprint,seed,slot,c["window_roots"],
                      history,Counts(),"history",c["prior_strength"])
    probe=None
    best=0.
    if schedule=="directed":
        keys=scope.keys()
        for x in old["roots_by_family"]["validate"]:
            for ask in rows[x]:
                if ask.context.key not in keys:
                    continue
                p=head.question(ask)
                if p and p["information"]*p["opposition"]>best:
                    best=p["information"]*p["opposition"]
                    q,probe=ask,p
        if probe:
            family="validate"
    if probe is None:
        probe=head.question(q)
    return q,family,dict(plain=old["shadows"]["history"],contrast=probe,
                         considered=old["roots_by_family"],targeted=best>0.)


def actor(b,scope,r,mode):
    if mode=="signed":
        return Scoped(b.anchor,b.moves,b,scope)
    return ConsequenceActor(b.anchor,b.moves,b,scope,Head(scope,r,mode!="masked"))


def learning(arena,events,b,origin,earlier,seed,c,history):
    raw,footprint,rows,points={},{},{},{}
    inherited=Scope(origin,earlier,c["neighbors"])
    draft=Scoped(b.anchor,b.moves,b,inherited)
    review=roots(arena,510000,c["zones"],c["discovery_each"])
    reserve=roots(arena,511000,c["zones"],c["question_each"])
    discover=[]
    for x in review:
        r=execute(arena,events,x,b,"ordinary_review")
        raw[x]=r
        footprint[x]=capture(b,r)
        p=execute(arena,events,x,draft,"past_draft_review")
        f=paired(b,r,p)
        if f:
            discover.append(f)
            events.append(dict(kind="observed_disagreement",case=x,fact=asdict(f)))
    for x in reserve:
        r=execute(arena,events,x,b,"ordinary_reserve")
        raw[x]=r
        rows[x],site=offered(b,r)
        points.update(site)
    reference=Reference((v for r in raw.values() for v in visit(b,r)),c["neighbors"])
    initial=(*earlier,*discover)
    base=Scope(origin,initial,c["neighbors"])
    keys=base.keys()
    pool=[x for x,qs in rows.items() if any(q.loss_proximity>0 or q.context.key in keys for q in qs)]
    Random(seed*7669).shuffle(pool)
    slots=min(len(pool),c["extra_max"])
    events.append(dict(kind="allowance",pool=pool,count=slots,review=tuple(review),reserve=tuple(reserve)))
    notes={a:list(initial) for a in ("common","directed")}
    order={a:list(pool) for a in notes}
    for j in range(slots):
        for a,m in notes.items():
            scope=Scope(origin,tuple(m),c["neighbors"])
            h=Head(scope,reference,True)
            q,family,read=choose(a,order[a],scope,h,rows,points,footprint,seed,j,c,history)
            events.append(dict(kind="question",arm=a,slot=j,case=q.root,context=asdict(q.context),
                               family=family,nominal=q.nominal,read=read))
            order[a].remove(q.root)
            k=q.context.key
            y=execute(arena,events,q.root,OneTest(b.anchor,b.moves,b,k),"paired_question",a)
            f=paired(b,raw[q.root],y)
            assert f and f.context==q.context and f.nominal==q.nominal
            m.append(f)
            nxt=Head(Scope(origin,tuple(m),c["neighbors"]),reference,True)
            previous=h.models.get(k)
            current=nxt.models.get(k)
            events.append(dict(kind="received",arm=a,case=q.root,fact=asdict(f),sign=f.state,
                               alternatives_before=len(previous.alternatives)-1 if previous else 0,
                               alternatives_after=len(current.alternatives)-1 if current else 0,
                               use_before=bool(previous and h.value(q.context)>0.),
                               use_after=bool(current and nxt.value(q.context)>0.)))
    derived={}
    for a in c["arms"]:
        key=a if a=="directed" else "common"
        derived[a]=actor(b,Scope(origin,tuple(notes[key]),c["neighbors"]),reference,a)
    return draft,derived


def study(arena,seed,index,source,previous,c,history):
    a,b,m,origin=compile_source(source,c["neighbors"])
    earlier=tuple(map(restore_fact,previous["earlier"]))
    events=[]
    inherited,drafts=learning(arena,events,b,origin,earlier,seed,c,history)
    panel=roots(arena,520000,c["zones"],c["whole_each"])
    future=roots(arena,530000,c["zones"],c["future_each"])
    again=roots(arena,540000,c["zones"],c["recheck_each"])
    held=roots(arena,550000,c["zones"],c["held_each"])
    final={}
    for arm in c["arms"]:
        p=whole(arena,events,arm,dict(current=a,basis=b,older=m,inherited=inherited,derived=drafts[arm]),
                panel,seed,"whole")
        for x in future:
            execute(arena,events,x,p,"ordinary_after",arm)
        final[arm]=whole(arena,events,arm,dict(current=p,prior=a,basis=b),again,seed,"recheck")
    for x in held:
        for role,p in (("prior",a),("basis",b),("inherited",inherited)):
            execute(arena,events,x,p,"held_"+role)
        for arm in c["arms"]:
            execute(arena,events,x,drafts[arm],"held_proposal",arm)
            execute(arena,events,x,final[arm],"held_live",arm)
    return dict(seed=seed,index=index,previous_seed=previous["previous_seed"],source=previous["source"],
                events=events,final={a:describe(p) for a,p in final.items()},totals=tally(events))


def life(job):
    i,s,src,previous,history=job
    arena=StudyArena(s)
    r=study(arena,s,i,src,previous,C,history)
    r["worlds"]=arena.archive()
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
        src,previous,bg,paths,oldpins=inputs(C)
        paths.extend(HERE/n for n in ("contract.json","MODEL.md","run_300.py","test_300.py"))
        paths.extend((REPO/"src/rfl_consequence_scope/__init__.py",V299/"run_299.py"))
        pins={k:digest(REPO/k) for k in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        old={a:book_excluding(bg,a) for a in {x["history"]["seed"] for x in src}}
        jobs=[(i,C["seed_start"]+i,src[r["source"]],r,old[src[r["source"]]["history"]["seed"]])
              for i,r in enumerate(previous)]
        write(OUT/"start.json",dict(contract=C,sources=src,prior=previous,background=bg,inputs=pins,
                                   utc=datetime.now(timezone.utc).isoformat()))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,seed,_,_,_),q in zip(jobs,pool.map(life,jobs),strict=True):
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
