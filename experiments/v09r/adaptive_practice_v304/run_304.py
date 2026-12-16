"""Practice opens only after a real question, and can follow the answer into a new question."""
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
V303=HERE.parent/"option_aware_opening_v303"
sys.path.insert(0,str(V303))
from run_303 import (NewArena,V301,describe as parent_description,digest,donor_book,execute,normalize,
                     original,read_opening,restore_menu,roots,rr,tally,write)
from rfl_adaptive_practice import First,Question,Second,SparsePractice
from rfl_live_response import Opening,Response,measured_output
from rfl_option_opening import ConcreteTrial,OptionActor,Practice
from rfl_retention import select

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def snapshot(c):
    start=V303/"run1/start.json"
    end=V303/"run1/exit.json"
    audit=V303/"audit_launch2/exit.json"
    catalog=V301/"run1/start.json"
    m=json.loads(start.read_bytes())
    assert json.loads(end.read_bytes())["code"]==json.loads(audit.read_bytes())["code"]==0
    files=[start,end,audit,catalog]
    previous=[]
    for i,r in enumerate(m["prior"]):
        seed=m["contract"]["seed_start"]+i
        file=V303/"run1/data"/f"{seed}.json.gz"
        files.append(file)
        with gzip.open(file,"rt",encoding="utf8") as f:
            z=json.load(f)
        assert (z["seed"],z["index"],z["source"])==(seed,i,r["source"])
        catalogued=[]
        phases={}
        for e in z["events"]:
            if e["kind"]=="obtained_menu":
                catalogued.append(e["menu"])
            elif e["kind"]=="selection" and e["arm"]=="joint_live":
                phases[e["phase"]]=e["decision"]["role"]
                if e["phase"]=="recheck":
                    break
        previous.append(dict(source=r["source"],ancestor=r["ancestor"],previous_seed=seed,
                             history=r,menus=catalogued,stages=phases,final=z["final"]["joint_live"]))
    assert len(previous)==c["life_count"]
    return m["sources"],previous,json.loads(catalog.read_bytes())["prior"],files,m["inputs"]


def existed(source,row,c,donors):
    parent,h=original(source,row["history"],c,donors)
    menus=tuple(map(restore_menu,row["menus"]))
    proposal=OptionActor(h.anchor,h.moves,h,"joint_live",Practice(menus,c["neighbors"]))
    active=dict(current=parent,first_only=h,new=proposal)[row["stages"]["whole"]]
    incumbent=dict(current=active,incumbent=parent,first_only=h)[row["stages"]["recheck"]]
    assert normalize(parent_description(incumbent))==row["final"]
    first,second=[],[]
    for m in menus:
        y0=m.branches[m.opening.was].ending
        for a,b in enumerate(m.branches):
            o=Opening(m.opening.tick,m.opening.was,a,m.opening.x)
            r=b.reply
            f=First(m.root,o,y0,b.ending,r.frame if r else None)
            first.append(f)
            if r:
                second.extend(Second(m.root,r.frame,j,b.ending,v) for j,v in enumerate(r.alternatives)
                              if j!=r.frame.base_action)
    return incumbent,h,first,second


def addr(h,raw):
    r=rr(raw)
    for i,p in enumerate(r.trace):
        a=p.at
        v=h.action(a.t,a.x,a.base,r.trace[:i])
        if v!=a.action:
            return Opening(i,a.action,v,tuple(a.x))
    return None


def readfirst(case,o,a,y0,run):
    t=o.tick
    opening=Opening(t,o.was,a,o.x)
    r=rr(run).trace
    assert r[t].at.action==a and r[t].at.x==o.x
    frame=None
    if len(r)>t+1:
        at=r[t+1].at
        frame=Response(opening,tuple(at.x),at.action,measured_output(r[t]))
    return First(case,opening,y0,run["result"],frame)


def open_questions(root,o,book):
    for a in range(4):
        f=book.a.get((root,a))
        if f is None:
            yield Question(root,o,a,None)
        elif f.response is not None:
            for b in range(4):
                if b!=f.response.base_action and (root,a,b) not in book.b:
                    yield Question(root,o,a,b)


def choose(mode,order,openings,book,width):
    candidates=[]
    exposed=[]
    for x in order:
        qs=list(open_questions(x,openings[x],book))
        if qs:
            exposed.append(x)
            candidates.extend(qs)
            if len(exposed)==width:
                break
    ranked=[(q,book.ask(q)) for q in candidates]
    ordered=ranked[0]
    greedy=max(ranked,key=lambda p:p[1]["benefit"])
    choice=max(ranked,key=lambda p:(p[1]["impact"],p[1]["benefit"])) if mode=="inquiry" else (
        greedy if mode=="greedy" else ordered)
    return (*choice,dict(ordered=asdict(ordered[0]),greedy=asdict(greedy[0]),window=tuple(exposed)))


def learn(arena,events,h,older_1,older_2,seed,c):
    b=h.backbone
    baseline,openings={},{}
    initials=[]
    for x in roots(arena,910000,c["zones"],c["ordinary_each"]):
        r=execute(arena,events,x,b,"ordinary_basis")
        o=addr(h,r)
        if o is not None:
            openings[x]=o
            baseline[x]=r
            v=readfirst(x,o,o.was,r["result"],r)
            initials.append(v)
            events.append(dict(kind="reached",case=x,opening=asdict(o),receipt=asdict(v)))
    order=list(openings)
    Random(seed*8261).shuffle(order)
    common_upper=min(c["paid_each"],3*len(openings)+3*sum(v.response is not None for v in initials))
    events.append(dict(kind="budget",roots=tuple(order),count=common_upper,old_first=len(older_1),old_tail=len(older_2)))
    actors={}
    for a in c["arms"]:
        firsts=[*older_1,*initials]
        tails=list(older_2)
        singles={(x,openings[x].was):raw for x,raw in baseline.items()}
        book=SparsePractice(firsts,tails,c["neighbors"])
        for slot in range(common_upper):
            q,p,alternatives=choose(a,order,openings,book,c["window"])
            o=q.opening
            steps_before=book.propose("joint_live",o)
            events.append(dict(kind="question",arm=a,slot=slot,proposal=asdict(q),reading=p,
                               alternatives=alternatives,decision_before=steps_before))
            x,u,v=q.root,q.first,q.second
            test=ConcreteTrial(b.anchor,b.moves,b,o.tick,u,v)
            played=execute(arena,events,x,test,"probe_open" if v is None else "probe_tail",a)
            if v is None:
                old=baseline[x]
                assert played["trace"][:o.tick]==old["trace"][:o.tick]
                result=readfirst(x,o,u,old["result"],played)
                firsts.append(result)
                singles[x,u]=played
            else:
                old=singles[x,u]
                assert played["trace"][:o.tick+1]==old["trace"][:o.tick+1]
                assert played["trace"][o.tick+1]["at"]["action"]==v
                f=book.a[x,u]
                result=Second(x,f.response,v,f.ending,played["result"])
                tails.append(result)
            book=SparsePractice(firsts,tails,c["neighbors"])
            steps_after=book.propose("joint_live",o)
            events.append(dict(kind="received",arm=a,slot=slot,proposal=asdict(q),
                               receipt=asdict(result),decision_after=steps_after))
        actors[a]=OptionActor(h.anchor,h.moves,h,"joint_live",book)
    return actors


def describe(p):
    if isinstance(p,OptionActor) and isinstance(p.book,SparsePractice):
        return dict(kind="adaptive_practice",mode=p.mode,first=parent_description(p.first),
                    ordinary_and_opened=tuple((v.root,v.where.tried) for v in p.book.first),
                    observed_continuations=tuple((v.root,v.response.first.tried,v.action) for v in p.book.second))
    return parent_description(p)


def whole(arena,events,arm,options,cases,seed,phase):
    plans={}
    for k,p in options.items():
        if p not in plans.values():
            plans[k]=p
    events.append(dict(kind="programs",phase=phase,arm=arm,options={k:describe(v) for k,v in plans.items()}))
    outcomes,steps={k:[] for k in plans},{k:0 for k in plans}
    for x in cases:
        for k,p in plans.items():
            y=execute(arena,events,x,p,phase+"_"+k,arm)
            outcomes[k].append(y["result"])
            steps[k]+=len(y["trace"])
    priority=list(plans)
    Random(seed*7043+len(phase)).shuffle(priority)
    chosen=select({k:tuple(y) for k,y in outcomes.items()},steps,tuple(priority))
    events.append(dict(kind="selection",phase=phase,arm=arm,decision=chosen))
    return plans[chosen["role"]]


def study(arena,seed,i,source,previous,c,donors):
    incumbent,h,f,t=existed(source,previous,c,donors)
    events=[]
    candidates=learn(arena,events,h,f,t,seed,c)
    panel=roots(arena,920000,c["zones"],c["whole_each"])
    future=roots(arena,930000,c["zones"],c["future_each"])
    again=roots(arena,940000,c["zones"],c["recheck_each"])
    held=roots(arena,950000,c["zones"],c["held_each"])
    final={}
    for a,p in candidates.items():
        q=whole(arena,events,a,dict(current=incumbent,first_only=h,new=p),panel,seed,"whole")
        for x in future:
            execute(arena,events,x,q,"ordinary_after",a)
        final[a]=whole(arena,events,a,dict(current=q,incumbent=incumbent,first_only=h),again,seed,"recheck")
    for x in held:
        execute(arena,events,x,h,"held_first")
        execute(arena,events,x,incumbent,"held_incumbent")
        for a,p in candidates.items():
            execute(arena,events,x,p,"held_proposal",a)
            execute(arena,events,x,final[a],"held_live",a)
    return dict(seed=seed,index=i,source=previous["source"],previous_seed=previous["previous_seed"],
                events=events,final={a:describe(p) for a,p in final.items()},totals=tally(events))


def life(job):
    i,s,src,old,donors=job
    arena=NewArena(s)
    z=study(arena,s,i,src,old,C,donors)
    z["worlds"]=arena.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as f:
        with gzip.open(f,"wt",compresslevel=3,encoding="utf8") as w:
            json.dump(z,w,separators=(",",":"),allow_nan=False)
    return z["totals"]


def main():
    OUT.mkdir()
    now,code=time.perf_counter(),1
    pins={}
    totals=Counter()
    try:
        (OUT/"data").mkdir()
        sources,prior,catalog,files,oldpins=snapshot(C)
        files.extend(HERE/x for x in ("contract.json","MODEL.md","run_304.py","test_304.py"))
        files.append(REPO/"src/rfl_adaptive_practice/__init__.py")
        pins={k:digest(REPO/k) for k in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in files)
        donors={a:donor_book(catalog,a) for a in {r["ancestor"] for r in prior}}
        jobs=[(i,C["seed_start"]+i,sources[r["source"]],r,donors[r["ancestor"]]) for i,r in enumerate(prior)]
        write(OUT/"start.json",dict(contract=C,sources=sources,prior=prior,inputs=pins,
                                   utc=datetime.now(timezone.utc).isoformat()))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,s,_,_,_),r in zip(jobs,pool.map(life,jobs),strict=True):
                totals.update(r)
                print(s,r["executions"],r["steps"],flush=True)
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
