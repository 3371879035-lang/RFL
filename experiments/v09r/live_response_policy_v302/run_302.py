"""Physically observe a response before choosing a second action."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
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
V301=HERE.parent/"pathway_feedback_v301"
sys.path.insert(0,str(V301))
from run_301 import (StudyArena,compile_source,describe as earlier_description,digest,donor_book,
                     receipt,restore_fact,roots,tally,visit,write)
from arena import Session
from review import rr
from rfl_consequence_scope import BaselineVisit,Reference
from rfl_live_response import Responder,Response,Responses,Reply,TestContinuation,first_edit,measured_output
from rfl_path_feedback import HeadWithPath,PathActor
from rfl_retention import select
from rfl_scope_learning import Scope,Scoped

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


class LiveSession(Session):
    """The plan is locked in inspect() before step() makes the first intervention."""
    def __init__(self,spec,program):
        super().__init__(spec,program.anchor,None)
        self.program=program
        self.committed=None
        self.journal=[]

    def inspect(self):
        item=super().inspect()
        if item is None:
            return None
        at,job=item
        action,record=self.program.decide(at.t,at.x,at.base,self.trace,self.committed)
        if record is not None:
            if record["kind"]=="opening":
                self.committed=record["planned"]
            self.journal.append(record)
        return replace(at,action=action),job


class LiveArena(StudyArena):
    def session(self,root,actor,override=None):
        if isinstance(actor,Responder):
            return LiveSession(self.specs[root],actor)
        return super().session(root,actor,override)


def execute(arena,events,root,actor,role,arm="shared"):
    s=arena.session(root,actor)
    raw=asdict(s.finish())
    e=dict(kind="run",role=role,arm=arm,case=root,**raw)
    if isinstance(actor,Responder):
        e["decisions"]=s.journal
    events.append(e)
    return e


def snapshot(c):
    start=V301/"run1/start.json"
    end=V301/"run1/exit.json"
    audit=V301/"audit_launch1/exit.json"
    assert json.loads(end.read_bytes())["code"]==json.loads(audit.read_bytes())["code"]==0
    m=json.loads(start.read_bytes())
    paths=[start,end,audit]
    sources=m["sources"]
    bases=[compile_source(x,c["neighbors"])[1] for x in sources]
    old=[]
    for i,h in enumerate(m["prior"]):
        source=h["source"]
        seed=m["contract"]["seed_start"]+i
        path=V301/"run1/data"/f"{seed}.json.gz"
        paths.append(path)
        with gzip.open(path,"rt",encoding="utf8") as f:
            z=json.load(f)
        assert (z["seed"],z["index"],z["source"])==(seed,i,source)
        initial,paid,ordinary=[],[],[]
        phase={}
        confidence={}
        definition=None
        for e in z["events"]:
            k=e["kind"]
            if k=="run" and e["role"] in ("ordinary_review","ordinary_reserve"):
                ordinary.extend(asdict(v) for v in visit(bases[source],e))
            elif k=="review_receipt":
                initial.append(e["receipt"])
            elif k=="received" and e["arm"]=="common":
                paid.append(e["receipt"])
                confidence=e["predictive_loglik"]
            elif k=="programs" and e["arm"]=="flow" and e["phase"]=="whole":
                definition=e["roles"]["derived"]
            elif k=="selection" and e["arm"]=="flow":
                phase[e["phase"]]=e["choice"]["role"]
                if e["phase"]=="recheck":
                    break
        assert len(paid)==m["contract"]["extra_max"] and definition is not None
        old.append(dict(source=source,previous_seed=seed,ancestor=h["ancestor"],earlier=h["earlier"],
                        imported=h["path"],review=initial,paid=paid,visits=ordinary,
                        confidence=confidence,first_descriptor=definition,choices=phase,final=z["final"]["flow"]))
    assert len(old)==c["life_count"]
    return sources,old,m["prior"],paths,m["inputs"]


def normalize(x):
    return json.loads(json.dumps(x,ensure_ascii=False))


def enrolled(source,prior,c,donors):
    a,b,m,origin=compile_source(source,c["neighbors"])
    p=tuple(map(receipt,prior["imported"]))
    earlier=tuple(map(restore_fact,prior["earlier"]))
    paths=(*p,*map(receipt,prior["review"]),*map(receipt,prior["paid"]))
    old_scope=Scope(origin,(*earlier,*(r.fact for r in p)),c["neighbors"])
    inherited=Scoped(b.anchor,b.moves,b,old_scope)
    rows=Scope(origin,(*earlier,*(r.fact for r in paths)),c["neighbors"])
    x=Reference((BaselineVisit(r["root"],r["t"],r["was"],tuple(r["x"]),tuple(r["lineage"]),r["result"])
                 for r in prior["visits"]),c["neighbors"])
    head=HeadWithPath(rows,x,paths,donors,"flow",Counter(prior["confidence"]))
    first=PathActor(b.anchor,b.moves,b,rows,head)
    assert normalize(earlier_description(first))==prior["first_descriptor"]
    p=dict(current=a,basis=b,older=m,inherited=inherited,derived=first)[prior["choices"]["whole"]]
    incumbent=dict(current=p,prior=a,basis=b)[prior["choices"]["recheck"]]
    assert normalize(earlier_description(incumbent))==prior["final"]
    return incumbent,first


def offered(h,raw):
    r=rr(raw)
    first=first_edit(h.backbone,r.trace)
    if first is None or len(r.trace)<=first.tick+1:
        return None
    t=first.tick+1
    at=r.trace[t].at
    return Response(first,tuple(at.x),at.action,measured_output(r.trace[t-1]))


def learning(arena,events,h,seed,c):
    basis={}
    frames={}
    for root in roots(arena,710000,c["zones"],c["ordinary_each"]):
        r=execute(arena,events,root,h,"ordinary_probe")
        basis[root]=r
        f=offered(h,r)
        if f:
            frames[root]=f
    queue=list(frames)
    Random(seed*8147).shuffle(queue)
    total=min(len(queue),c["maximum_sites"])
    events.append(dict(kind="budget",sites=tuple(queue),count=total))
    observations=[]
    for slot in range(total):
        before=Responses(observations,c["neighbors"])
        candidates=queue[:c["window"]]
        reads={}
        for x in candidates:
            f=frames[x]
            reads[x]={m:before.read(m,f.first,f) for m in c["arms"]}
        def disagree(x):
            p=reads[x]
            return (p["live"].action!=p["state"].action,p["live"].action!=p["plan"].action)
        x=candidates[0] if slot<c["preallocated"] else max(candidates,key=disagree)
        f=frames[x]
        y0=basis[x]["result"]
        labels=[None]*4
        labels[f.base_action]=y0
        t=f.first.tick+1
        events.append(dict(kind="question",case=x,slot=slot,matched_aside_first=candidates[0],window=candidates,
                           frame=asdict(f),forecasts={m:asdict(v) for m,v in reads[x].items()}))
        queue.remove(x)
        for a in range(4):
            if a!=f.base_action:
                p=TestContinuation(h.anchor,h.moves,h,t,a)
                r=execute(arena,events,x,p,f"branch_{a}")
                assert r["trace"][:t]==basis[x]["trace"][:t]
                assert r["trace"][t]["at"]["action"]==a
                labels[a]=r["result"]
        evidence=Reply(x,f,y0,tuple(labels))
        observations.append(evidence)
        renewed=Responses(observations,c["neighbors"])
        diffs={}
        for r in candidates:
            if r==x:
                continue
            w=frames[r]
            last=reads[r]["live"].action
            next_=renewed.read("live",w.first,w).action
            if next_!=last:
                diffs[r]=(last,next_)
        events.append(dict(kind="observed",case=x,reply=asdict(evidence),changed_other_reached=diffs))
    return Responses(observations,c["neighbors"])


def description(p):
    if isinstance(p,Responder):
        return dict(kind="live_response",mode=p.mode,first=earlier_description(p.first),
                    observed_roots=tuple(r.root for r in p.book.rows))
    return earlier_description(p)


def whole(arena,events,arm,options,cases,seed,phase):
    real={}
    for k,p in options.items():
        if p not in real.values():
            real[k]=p
    events.append(dict(kind="programs",phase=phase,arm=arm,options={k:description(v) for k,v in real.items()}))
    profiles,steps={k:[] for k in real},{k:0 for k in real}
    for x in cases:
        for k,p in real.items():
            q=execute(arena,events,x,p,phase+"_"+k,arm)
            profiles[k].append(q["result"])
            steps[k]+=len(q["trace"])
    priority=list(real)
    Random(seed*7043+len(phase)).shuffle(priority)
    d=select({k:tuple(q) for k,q in profiles.items()},steps,tuple(priority))
    events.append(dict(kind="selection",phase=phase,arm=arm,decision=d))
    return real[d["role"]]


def study(arena,seed,index,source,prior,c,donors):
    current,h=enrolled(source,prior,c,donors)
    events=[]
    book=learning(arena,events,h,seed,c)
    panel=roots(arena,720000,c["zones"],c["whole_each"])
    future=roots(arena,730000,c["zones"],c["future_each"])
    again=roots(arena,740000,c["zones"],c["recheck_each"])
    held=roots(arena,750000,c["zones"],c["held_each"])
    options={a:Responder(h.anchor,h.moves,h,a,book) for a in c["arms"]}
    kept={}
    for a,p in options.items():
        q=whole(arena,events,a,dict(current=current,first_only=h,new=p),panel,seed,"whole")
        for x in future:
            execute(arena,events,x,q,"ordinary_after",a)
        kept[a]=whole(arena,events,a,dict(current=q,incumbent=current,first_only=h),again,seed,"recheck")
    for x in held:
        execute(arena,events,x,h,"held_first")
        execute(arena,events,x,current,"held_incumbent")
        for a,p in options.items():
            execute(arena,events,x,p,"held_proposal",a)
            execute(arena,events,x,kept[a],"held_live",a)
    return dict(seed=seed,index=index,source=prior["source"],earlier_seed=prior["previous_seed"],events=events,
                final={a:description(p) for a,p in kept.items()},totals=tally(events))


def life(job):
    i,s,src,old,donors=job
    arena=LiveArena(s)
    r=study(arena,s,i,src,old,C,donors)
    r["worlds"]=arena.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as f:
        with gzip.open(f,"wt",compresslevel=3,encoding="utf8") as h:
            json.dump(r,h,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    return r["totals"]


def main():
    OUT.mkdir()
    now,code=time.perf_counter(),1
    pins={}
    total=Counter()
    try:
        (OUT/"data").mkdir()
        source,prior,catalog,paths,oldpins=snapshot(C)
        paths.extend(HERE/n for n in ("contract.json","MODEL.md","run_302.py","test_302.py"))
        paths.append(REPO/"src/rfl_live_response/__init__.py")
        pins={k:digest(REPO/k) for k in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        books={a:donor_book(catalog,a) for a in {r["ancestor"] for r in prior}}
        jobs=[(i,C["seed_start"]+i,source[r["source"]],r,books[r["ancestor"]]) for i,r in enumerate(prior)]
        write(OUT/"start.json",dict(contract=C,sources=source,prior=prior,inputs=pins,
                                   source_catalog="V301/run1/start.json:prior",utc=datetime.now(timezone.utc).isoformat()))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,s,_,_,_),r in zip(jobs,pool.map(life,jobs),strict=True):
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
