"""Observed action trajectories can support and contradict an explanation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime,timezone
from math import log
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V300=HERE.parent/"paired_consequence_scope_v300"
sys.path.insert(0,str(V300))
from run_300 import (StudyArena,book_excluding,capture,choose,compile_source,descriptor,digest,
                     execute,offered,paired,restore_fact,roots,tally,visit,write)
from rfl_consequence_scope import Reference
from rfl_path_feedback import Donors,Effect,HeadWithPath,PathActor,Receipt,VIEWS,observed
from rfl_retention import select
from rfl_scope_learning import OneTest,Scope,Scoped

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def receipt(v):
    p=v["path"]
    return Receipt(restore_fact(v["fact"]),Effect(tuple(p["immediate"]),tuple(p["later"])))


def inputs(c):
    path=V300/"run1/start.json"
    last=V300/"run1/exit.json"
    audit=V300/"audit_launch1/exit.json"
    m=json.loads(path.read_bytes())
    assert json.loads(last.read_bytes())["code"]==json.loads(audit.read_bytes())["code"]==0
    sources=m["sources"]
    files=[path,last,audit]
    rows=[]
    basis=[compile_source(s,c["neighbors"])[1] for s in sources]
    for i,old in enumerate(m["prior"]):
        s=m["contract"]["seed_start"]+i
        f=V300/"run1/data"/f"{s}.json.gz"
        files.append(f)
        with gzip.open(f,"rt",encoding="utf8") as g:
            z=json.load(g)
        j=old["source"]
        assert (z["seed"],z["source"],z["index"])==(s,j,i)
        ordinary,tried={},{}
        r=[]
        for e in z["events"]:
            k,x=e["kind"],e.get("case")
            if k=="programs":
                break
            if k=="run":
                role=e["role"]
                if role in ("ordinary_review","ordinary_reserve"):
                    ordinary[x]=e
                elif role=="past_draft_review" or (role=="paired_question" and e["arm"]=="directed"):
                    tried[x]=e
            elif k=="observed_disagreement" or (k=="received" and e["arm"]=="directed"):
                b,a=ordinary[x],tried[x]
                p=paired(basis[j],b,a)
                assert p==restore_fact(e["fact"])
                rr=observed(p,b,a)
                r.append(asdict(rr))
        assert len({p["fact"]["root"] for p in r})==len(r)
        rows.append(dict(source=j,old_seed=s,ancestor=sources[j]["history"]["seed"],
                         earlier=old["earlier"],path=r))
    assert len(rows)==c["life_count"]
    return sources,rows,m["background"],files,m["inputs"]


def donor_book(catalog,excluded):
    return Donors(receipt(r) for t in catalog if t["ancestor"]!=excluded for r in t["path"])


def describe(actor):
    if isinstance(actor,PathActor):
        return dict(kind="path_feedback",basis=descriptor(actor.backbone),views=actor.head.names,
                    confidence=actor.head.weights,
                    actual_pairs=[(r.root,asdict(r.context.key),r.nominal,r.actual)
                                  for r in actor.notes.destination])
    return descriptor(actor)


def whole(arena,events,arm,programs,starts,seed,phase):
    choices={}
    for role,p in programs.items():
        if p not in choices.values():
            choices[role]=p
    events.append(dict(kind="programs",arm=arm,phase=phase,roles={k:describe(p) for k,p in choices.items()}))
    results,steps={k:[] for k in choices},{k:0 for k in choices}
    for x in starts:
        for k,p in choices.items():
            r=execute(arena,events,x,p,phase+"_"+k,arm)
            results[k].append(r["result"])
            steps[k]+=len(r["trace"])
    order=list(choices)
    Random(seed*7919+len(phase)).shuffle(order)
    choice=select({k:tuple(v) for k,v in results.items()},steps,tuple(order))
    events.append(dict(kind="selection",phase=phase,arm=arm,choice=choice))
    return choices[choice["role"]]


def query(seek,remaining,notes,head,rows,points,footprint,seed,slot,c,history):
    original,family,terminal=choose("directed",remaining,notes,head.terminal,rows,points,footprint,
                                    seed,slot,c,history)
    ask,answer=original,head.probe(original)
    rank=0.
    if seek:
        keys=notes.keys()
        for x in terminal["considered"]["validate"]:
            for q in rows[x]:
                if q.context.key not in keys:
                    continue
                read=head.probe(q)
                if read and read["priority"]>rank:
                    ask,answer,rank=q,read,read["priority"]
        if rank>0.:
            family="validate"
    return ask,family,dict(path=answer,targeted=rank>0.,terminal_case=original.root,
                           terminal_context=asdict(original.context),frames=terminal["considered"])


def learn(arena,events,b,origin,old,seed,c,history,donors):
    past_path=tuple(map(receipt,old["path"]))
    earlier=tuple(map(restore_fact,old["earlier"]))
    told=(*earlier,*(p.fact for p in past_path))
    inherited=Scoped(b.anchor,b.moves,b,Scope(origin,told,c["neighbors"]))
    review=roots(arena,610000,c["zones"],c["discovery_each"])
    reserve=roots(arena,611000,c["zones"],c["question_each"])
    raw,footprint,rows,points={},{},{},{}
    known=list(past_path)
    for x in review:
        r=execute(arena,events,x,b,"ordinary_review")
        raw[x]=r
        footprint[x]=capture(b,r)
        trial=execute(arena,events,x,inherited,"inherited_review")
        f=paired(b,r,trial)
        if f:
            p=observed(f,r,trial)
            known.append(p)
            events.append(dict(kind="review_receipt",case=x,receipt=asdict(p)))
    for x in reserve:
        r=execute(arena,events,x,b,"ordinary_reserve")
        raw[x]=r
        rows[x],other=offered(b,r)
        points.update(other)
    r=Reference((p for raw_ in raw.values() for p in visit(b,raw_)),c["neighbors"])

    def scope(paths):
        return Scope(origin,(*earlier,*(p.fact for p in paths)),c["neighbors"])

    keys=scope(known).keys()
    pickable=[x for x,q in rows.items() if any(p.loss_proximity>0 or p.context.key in keys for p in q)]
    Random(seed*7669).shuffle(pickable)
    count=min(len(pickable),c["extra_max"])
    events.append(dict(kind="budget",roots=pickable,count=count,review=tuple(review),reserve=tuple(reserve)))
    paths={a:list(known) for a in ("common","active")}
    order={a:list(pickable) for a in paths}
    log_likelihood={a:Counter() for a in paths}
    for j in range(count):
        for a,past in paths.items():
            notes=scope(past)
            ll=log_likelihood[a]
            old_head=HeadWithPath(notes,r,past,donors,"flow",ll)
            q,family,v=query(a=="active",order[a],notes,old_head,rows,points,footprint,seed,j,c,history)
            events.append(dict(kind="question",arm=a,case=q.root,slot=j,context=asdict(q.context),
                               nominal=q.nominal,family=family,read=v))
            order[a].remove(q.root)
            k=q.context.key
            a_run=execute(arena,events,q.root,OneTest(b.anchor,b.moves,b,k),"paired_question",a)
            old_run=raw[q.root]
            f=paired(b,old_run,a_run)
            assert f and f.context==q.context and f.nominal==q.nominal
            p=observed(f,old_run,a_run)
            before=old_head.value(q.context) if k in old_head.models else None
            if v["path"]:
                for n,values in v["path"]["predictions"].items():
                    ll[n]+=log(values[f.actual])
            past.append(p)
            next_head=HeadWithPath(scope(past),r,past,donors,"flow",ll)
            after=next_head.value(q.context) if k in next_head.models else None
            events.append(dict(kind="received",arm=a,case=q.root,receipt=asdict(p),predictive_loglik=dict(ll),
                               before=before,after=after))
    drafts={}
    for a in c["arms"]:
        key=a if a=="active" else "common"
        rows=paths[key]
        notes=scope(rows)
        h=HeadWithPath(notes,r,rows,donors,a,log_likelihood[key])
        drafts[a]=PathActor(b.anchor,b.moves,b,notes,h)
    return inherited,drafts


def study(arena,seed,index,source,prior,c,history,donors):
    a,b,m,origin=compile_source(source,c["neighbors"])
    events=[]
    inherited,drafts=learn(arena,events,b,origin,prior,seed,c,history,donors)
    panel=roots(arena,620000,c["zones"],c["whole_each"])
    future=roots(arena,630000,c["zones"],c["future_each"])
    again=roots(arena,640000,c["zones"],c["recheck_each"])
    held=roots(arena,650000,c["zones"],c["held_each"])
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
    return dict(seed=seed,index=index,source=prior["source"],old_seed=prior["old_seed"],events=events,
                final={a:describe(p) for a,p in final.items()},totals=tally(events))


def life(job):
    i,s,src,prior,history,donors=job
    arena=StudyArena(s)
    r=study(arena,s,i,src,prior,C,history,donors)
    r["worlds"]=arena.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(r,f,separators=(",",":"),allow_nan=False)
    return r["totals"]


def main():
    OUT.mkdir()
    now,code=time.perf_counter(),1
    pins={}
    total=Counter()
    try:
        (OUT/"data").mkdir()
        src,prior,bg,paths,oldpins=inputs(C)
        paths.extend(HERE/n for n in ("contract.json","MODEL.md","run_301.py","test_301.py"))
        paths.append(REPO/"src/rfl_path_feedback/__init__.py")
        pins={k:digest(REPO/k) for k in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        families={a:(book_excluding(bg,a),donor_book(prior,a)) for a in {r["ancestor"] for r in prior}}
        jobs=[(i,C["seed_start"]+i,src[r["source"]],r,*families[r["ancestor"]]) for i,r in enumerate(prior)]
        write(OUT/"start.json",dict(contract=C,sources=src,prior=prior,background=bg,inputs=pins,
                                   donor_pairs=sum(len(r["path"]) for r in prior),utc=datetime.now(timezone.utc).isoformat()))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,s,_,_,_,_),r in zip(jobs,pool.map(life,jobs),strict=True):
                total.update(r)
                print(s,r["executions"],r["steps"],flush=True)
        assert total["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=total,parameter_updates=0,
              unchanged=bool(pins) and all(digest(REPO/k)==v for k,v in pins.items()),
              elapsed=time.perf_counter()-now,utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
