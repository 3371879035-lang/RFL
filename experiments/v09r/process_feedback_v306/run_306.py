"""Learn which observed process relation changed, then use a real response in time."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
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
V305=HERE.parent/"persistent_feedback_v305"
sys.path.insert(0,str(V305))
from run_305 import (ChangingArena,Memory,V301,addr,choose,describe as previous_description,digest,
                     donor_book,execute,normalize,open_questions,ordinary,read_first,read_second,
                     readfirst,restored,roots,tally,write)
from rfl_adaptive_practice import Second
from rfl_option_opening import ConcreteTrial,OptionActor
from rfl_process_feedback import CHANNELS,LiveProcessActor,Process,StepFact,read_step
from rfl_retention import select
from rfl_revision import Comparison

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def compare_record(r):
    return Comparison(r["root"],tuple(r["key"]),tuple(r["x"]),
                      r["inherited_probability"],r["recent_probability"])


def anchors_at(raw,t):
    return tuple(read_step(raw["case"],e) for e in raw["trace"][t:t+2])


def snapshot(c):
    start=V305/"run1/start.json"
    end=V305/"run1/exit.json"
    audit=V305/"audit_launch1/exit.json"
    catalog=V301/"run1/start.json"
    m=json.loads(start.read_bytes())
    assert json.loads(end.read_bytes())["code"]==json.loads(audit.read_bytes())["code"]==0
    paths=[start,end,audit,catalog]
    previous=[]
    for i,x in enumerate(m["prior"]):
        s=m["contract"]["seed_start"]+i
        file=V305/"run1/data"/f"{s}.json.gz"
        paths.append(file)
        with gzip.open(file,"rt",encoding="utf8") as stream:
            z=json.load(stream)
        assert (z["seed"],z["index"],z["source"])==(s,i,x["source"])
        added_first=[]; added_tail=[]; comparisons=[]; observed_steps={}
        baseline,sites={},{}
        question=None
        kept=None
        for e in z["events"]:
            k,a,r=e["kind"],e.get("arm"),e.get("case")
            if k=="run":
                role=e["role"]
                if role=="ordinary_basis":
                    baseline[r]=e
                elif role=="ordinary_live" and a=="scoped" and r in sites:
                    observed_steps.update((f,None) for f in anchors_at(e,sites[r]))
                elif role in ("probe_open","probe_tail") and a=="scoped":
                    t=question["opening"]["tick"]+int(question["second"] is not None)
                    observed_steps[read_step(r,e["trace"][t])]=None
            elif k=="reached":
                added_first.append(e["receipt"])
                sites[r]=e["opening"]["tick"]
                observed_steps.update((f,None) for f in anchors_at(baseline[r],sites[r]))
            elif k=="question" and a=="scoped":
                question=e["ideation"]
            elif k=="ordinary_observed" and a=="scoped":
                (added_first if e["second"] is None else added_tail).append(e["receipt"])
            elif k=="observed" and a=="scoped":
                if e["ideation"]["second"] is None:
                    added_first.append(e["fact"])
                    if e["earlier_pair"]:
                        added_tail.append(e["earlier_pair"])
                else:
                    added_tail.append(e["fact"])
                if e["comparison"]:
                    comparisons.append(e["comparison"])
            elif k=="adopt" and a=="scoped":
                role=e["decision"]["role"]
                if role=="draft":
                    kept=[len(added_first),len(added_tail),len(comparisons)]
                elif role=="anchor":
                    kept=None
        previous.append(dict(source=x["source"],ancestor=x["ancestor"],previous_seed=s,enrolled=x,
                             first=added_first,tail=added_tail,comparisons=comparisons,kept=kept,
                             steps=[asdict(f) for f in observed_steps],final=z["final"]["scoped"]))
    assert len(previous)==c["life_count"]
    return m["sources"],previous,json.loads(catalog.read_bytes())["prior"],paths,m["inputs"]


def restore(source,prior,c,donor):
    p,h,old_first,old_tail=restored(source,prior["enrolled"],c,donor)
    f=tuple(map(read_first,prior["first"]))
    t=tuple(map(read_second,prior["tail"]))
    m=tuple(map(compare_record,prior["comparisons"]))
    if prior["kept"]:
        a,b,k=prior["kept"]
        book=Memory(old_first,old_tail,"scoped")
        book.first=list(f[:a]); book.second=list(t[:b]); book.calibration=list(m[:k])
        actual=OptionActor(h.anchor,h.moves,h,"joint_live",book.reader(c))
    else:
        actual=p
    assert normalize(previous_description(actual))==prior["final"]
    s=tuple(StepFact(x["root"],x["time"],tuple(x["x"]),x["action"],tuple(x["signals"])) for x in prior["steps"])
    return actual,h,(*old_first,*f),(*old_tail,*t),m,s


class Learning(Memory):
    def __init__(self,f,t,companions,steps,mode):
        super().__init__(f,t,"scoped")
        self.calibration=list(companions) if mode=="ending" else []
        self.mode=mode
        self.archive=steps
        self.steps={}

    def observed(self,records):
        self.steps.update((v,None) for v in records)

    def process(self,c):
        return Process(self.archive,tuple(self.steps)[-c["process_window"]:],c["neighbors"])


def location(q,book):
    if q.second is None:
        return q.opening.x,q.first,q.opening.tick
    f=book.a[q.root,q.first].response
    return f.current,q.second,q.opening.tick+1


def select_question(mode,order,op,book,pending,c,proc):
    q,p,conflict,window=choose(order,op,book,pending,c["window"])
    actual=q
    if mode!="ending":
        candidates=[]
        for x in window:
            for candidate in open_questions(x,op[x],book):
                k=candidate.second is None and pending.get((x,candidate.first),(0,0,False))[2]
                if k==conflict:
                    candidates.append((candidate,book.ask(candidate)))
        short=sorted(candidates,key=lambda v:(v[1]["impact"],v[1]["benefit"]),reverse=True)[:c["shortlist"]]
        rank=[]
        for test,read in short:
            x,a,t=location(test,book)
            worlds=proc.opening(x,a,test.root)
            m=book.reads(test)
            split=m["old"] is not None and (m["old_vote"]>0)!=(m["recent_vote"]>0)
            rank.append((test,read,(max(worlds) if split else 0.,read["impact"],read["benefit"])))
        q,p,_=max(rank,key=lambda x:x[2])
    x,a,t=location(q,book)
    return q,p,conflict,window,actual,proc.opening(x,a,q.root)


def examine(arena,events,a,mem,h,basis,op,c,schedule,count,singles,pending):
    b=h.backbone
    book=mem.reader(c)
    for slot in range(count):
        sensor=mem.process(c)
        q,summary,isolates,window,would_ask,prior=select_question(mem.mode,schedule,op,book,pending,c,sensor)
        contrast=book.reads(q)
        x,u,w=q.root,q.first,q.second
        t=q.opening.tick
        expected=location(q,book)
        events.append(dict(kind="question",arm=a,slot=slot,ideation=asdict(q),isolates=isolates,
                           old_question=asdict(would_ask),reading=summary,models=contrast,
                           process_planning=prior,location=expected,proposal=book.propose("joint_live",q.opening),
                           window=window))
        actor=ConcreteTrial(b.anchor,b.moves,b,t,u,w)
        trial=execute(arena,events,x,actor,"probe_open" if w is None else "probe_tail",a)
        earlier=None
        if w is None:
            origin=basis[x]
            assert origin["trace"][:t]==trial["trace"][:t]
            fact=readfirst(x,q.opening,u,origin["result"],trial)
            mem.first.append(fact)
            singles[x,u]=trial
            if (x,u) in pending:
                late,raw,loss=pending.pop((x,u))
                assert trial["trace"][:t+1]==raw["trace"][:t+1] and fact.response is not None
                earlier=Second(x,fact.response,late,fact.ending,raw["result"])
                mem.second.append(earlier)
        else:
            f=book.a[x,u]
            assert trial["trace"][:t+1]==singles[x,u]["trace"][:t+1] and trial["trace"][t+1]["at"]["action"]==w
            fact=Second(x,f.response,w,f.ending,trial["result"])
            mem.second.append(fact)
        measured=read_step(x,trial["trace"][expected[2]])
        assert (measured.x,measured.action,measured.time)==expected
        evidence=sensor.observe(measured.x,measured.action,measured.signals,x)
        result=None
        if mem.mode=="ending":
            if contrast["old"] is not None:
                result=Comparison(x,contrast["key"],contrast["x"],contrast["old"][fact.ending],
                                  contrast["recent"][fact.ending])
        elif evidence is not None:
            result=Comparison(x,contrast["key"],contrast["x"],evidence["archive"],evidence["alternative"])
        if result:
            mem.calibration.append(result)
        mem.observed((measured,))
        book=mem.reader(c)
        events.append(dict(kind="observed",arm=a,slot=slot,ideation=asdict(q),fact=asdict(fact),
                           earlier_pair=asdict(earlier) if earlier else None,step=asdict(measured),process=evidence,
                           comparison=asdict(result) if result else None,
                           proposal=book.propose("joint_live",q.opening)))
    if mem.mode=="ending":
        return OptionActor(h.anchor,h.moves,h,"joint_live",book)
    return LiveProcessActor(h.anchor,h.moves,h,"joint_live",book,mem.process(c),mem.mode=="live")


def description(a):
    if isinstance(a,LiveProcessActor):
        return dict(kind="process_link",instant=a.instant,parent=previous_description(a),
                    inherited_steps=sum(len(v) for v in a.process.old.by_action.values()),
                    recent_steps=sum(len(v) for v in a.process.fresh.by_action.values()))
    return previous_description(a)


def panel(arena,events,a,incumbent,anchor,candidate,bank,seed):
    choices={}
    for k,p in (("current",incumbent),("anchor",anchor),("draft",candidate)):
        if p not in choices.values():
            choices[k]=p
    specs={k:description(p) for k,p in choices.items()}
    events.append(dict(kind="programs",arm=a,actors=specs))
    goals,steps={k:[] for k in choices},{k:0 for k in choices}
    for x in bank:
        for k,p in choices.items():
            r=execute(arena,events,x,p,"panel_"+k,a)
            goals[k].append(r["result"])
            steps[k]+=len(r["trace"])
    priority=list(choices)
    Random(seed*7043).shuffle(priority)
    r=select({k:tuple(y) for k,y in goals.items()},steps,tuple(priority))
    events.append(dict(kind="adopt",arm=a,decision=r,chosen=specs[r["role"]]))
    return choices[r["role"]]


def study(arena,seed,i,source,previous,c,donors):
    anchor,h,f,t,m,all_steps=restore(source,previous,c,donors)
    events=[]
    arms=c["arms"]
    memory={a:Learning(f,t,m,all_steps,a) for a in arms}
    current=dict.fromkeys(arms,anchor)
    for wave,mode in enumerate(c["worlds"]):
        arena.set_world(mode)
        events.append(dict(kind="cycle",wave=wave,world=mode))
        op,basis={},{}
        for x in roots(arena,1310000+wave*1000,c["zones"],c["ordinary_each"]):
            raw=execute(arena,events,x,h.backbone,"ordinary_basis")
            basis[x]=raw
            o=addr(h,raw)
            if o:
                op[x]=o
                result=readfirst(x,o,o.was,raw["result"],raw)
                for mem in memory.values():
                    mem.first.append(result)
                    mem.observed(anchors_at(raw,o.tick))
                events.append(dict(kind="reached",case=x,opening=asdict(o),receipt=asdict(result)))
        schedule=list(op)
        Random(seed*8261+wave*107).shuffle(schedule)
        prepared={}
        for a in arms:
            cur=len(events)
            prepared[a]=ordinary(arena,events,current[a],h,a,memory[a],basis,op)
            # Frozen incumbent has already acted, then we receive the new physical evidence.
            for e in events[cur:]:
                if e["kind"]=="run" and e["case"] in op:
                    memory[a].observed(anchors_at(e,op[e["case"]].tick))
        legal={}
        for a,mem in memory.items():
            book=mem.reader(c)
            legal[a]=sum(len(tuple(open_questions(x,op[x],book))) for x in schedule)
        budget=min(c["paid_each"],*legal.values())
        events.append(dict(kind="budget",roots=tuple(schedule),count=budget,preexisting=legal))
        candidates={a:examine(arena,events,a,memory[a],h,basis,op,c,schedule,budget,*prepared[a]) for a in arms}
        bank=roots(arena,1410000+wave*1000,c["zones"],c["panel_each"])
        for a in arms:
            current[a]=panel(arena,events,a,current[a],anchor,candidates[a],bank,seed+wave)
        alternate=current["live"]
        if isinstance(alternate,LiveProcessActor) and alternate.instant:
            alternate=replace(alternate,instant=False)
        events.append(dict(kind="held_bank",wave=wave,world=mode))
        for x in roots(arena,1510000+wave*1000,c["zones"],c["held_each"]):
            execute(arena,events,x,anchor,"held_anchor")
            for a in arms:
                execute(arena,events,x,current[a],"held_live",a)
            execute(arena,events,x,alternate,"held_same_memory","ablation")
    return dict(seed=seed,index=i,source=previous["source"],previous_seed=previous["previous_seed"],
                events=events,final={a:description(p) for a,p in current.items()},totals=tally(events))


def life(job):
    i,s,source,prior,donors=job
    arena=ChangingArena(s)
    r=study(arena,s,i,source,prior,C,donors)
    r["worlds"]=arena.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(r,f,separators=(",",":"),allow_nan=False)
    return r["totals"]


def main():
    OUT.mkdir()
    now,code=time.perf_counter(),1
    pins={}
    total=Counter()
    try:
        (OUT/"data").mkdir()
        src,prior,catalog,files,oldpins=snapshot(C)
        files.extend(HERE/x for x in ("contract.json","MODEL.md","run_306.py","test_306.py"))
        files.append(REPO/"src/rfl_process_feedback/__init__.py")
        pins={p:digest(REPO/p) for p in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in files)
        books={a:donor_book(catalog,a) for a in {r["ancestor"] for r in prior}}
        jobs=[(i,C["seed_start"]+i,src[r["source"]],r,books[r["ancestor"]]) for i,r in enumerate(prior)]
        write(OUT/"start.json",dict(contract=C,sources=src,prior=prior,inputs=pins,
                                   utc=datetime.now(timezone.utc).isoformat()))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,s,_,_,_),q in zip(jobs,pool.map(life,jobs),strict=True):
                total.update(q)
                print(s,q["executions"],q["steps"],flush=True)
        assert total["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/p)==v for p,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=total,parameter_updates=0,
            unchanged=bool(pins) and all(digest(REPO/p)==v for p,v in pins.items()),
            elapsed=time.perf_counter()-now,utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
