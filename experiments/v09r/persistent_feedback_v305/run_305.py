"""One persistent learner per life, ordinary experience and real experiments across A/B/A."""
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
V304=HERE.parent/"adaptive_practice_v304"
sys.path.insert(0,str(V304))
from run_304 import (NewArena,V301,addr,describe as learned_description,digest,donor_book,
                     execute,existed,normalize,open_questions,readfirst,roots,rr,tally,write)
from locate_use_304 import read_first,read_second
from rfl_adaptive_practice import Second,SparsePractice
from rfl_option_opening import ConcreteTrial,OptionActor
from rfl_retention import select
from rfl_revision import Comparison,PersistentPractice

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def transformed(p,mode):
    return replace(p,cutoff=max(4,p.cutoff-2)) if mode=="thermal_change" and p.intake>=2 else p


class ChangingArena(NewArena):
    def __init__(self,seed):
        super().__init__(seed)
        self.mode="ordinary"

    def set_world(self,m):
        self.mode=m

    def allocate(self,offset,n,region):
        roots=super().allocate(offset,n,region)
        for x in roots:
            self.specs[x]=transformed(self.specs[x],self.mode)
        return roots


def snapshot(c):
    start=V304/"run1/start.json"
    end=V304/"run1/exit.json"
    audit=V304/"audit_launch1/exit.json"
    catalog=V301/"run1/start.json"
    m=json.loads(start.read_bytes())
    assert json.loads(end.read_bytes())["code"]==json.loads(audit.read_bytes())["code"]==0
    paths=[start,end,audit,catalog]
    prior=[]
    for i,r in enumerate(m["prior"]):
        s=m["contract"]["seed_start"]+i
        path=V304/"run1/data"/f"{s}.json.gz"
        paths.append(path)
        with gzip.open(path,"rt",encoding="utf8") as f:
            z=json.load(f)
        assert (z["seed"],z["index"],z["source"])==(s,i,r["source"])
        new_first=[]; new_second=[]
        stages={}
        for e in z["events"]:
            k=e["kind"]
            if k=="reached":
                new_first.append(e["receipt"])
            elif k=="received" and e["arm"]=="inquiry":
                (new_first if e["proposal"]["second"] is None else new_second).append(e["receipt"])
            elif k=="selection" and e["arm"]=="inquiry":
                stages[e["phase"]]=e["decision"]["role"]
                if e["phase"]=="recheck":
                    break
        prior.append(dict(source=r["source"],ancestor=r["ancestor"],previous_seed=s,enrolled=r,
                          first=new_first,second=new_second,stages=stages,final=z["final"]["inquiry"]))
    assert len(prior)==c["life_count"]
    return m["sources"],prior,json.loads(catalog.read_bytes())["prior"],paths,m["inputs"]


def restored(source,old,c,donor):
    p,h,f,t=existed(source,old["enrolled"],c,donor)
    first=(*f,*map(read_first,old["first"]))
    tail=(*t,*map(read_second,old["second"]))
    q=OptionActor(h.anchor,h.moves,h,"joint_live",SparsePractice(first,tail,c["neighbors"]))
    choice=dict(current=p,first_only=h,new=q)[old["stages"]["whole"]]
    current=dict(current=choice,incumbent=p,first_only=h)[old["stages"]["recheck"]]
    assert normalize(learned_description(current))==old["final"]
    return current,h,first,tail


class Memory:
    def __init__(self,first,second,tag):
        self.archive_first=first
        self.archive_second=second
        self.first=[]
        self.second=[]
        self.calibration=[]
        self.tag=tag

    def reader(self,c):
        return PersistentPractice(self.archive_first,self.archive_second,self.first,self.second,
                                  self.calibration,c["neighbors"],c["recent_window"],self.tag)


def what_changed(backbone,r):
    trace=rr(r).trace
    return {s.at.t:s.at.action for i,s in enumerate(trace)
            if s.at.action!=backbone.action(s.at.t,s.at.x,s.at.base,trace[:i])}


def ordinary(arena,events,current,h,a,mem,basis,openings):
    singles={}
    pending={}
    for x,base in basis.items():
        actual=execute(arena,events,x,current,"ordinary_live",a)
        o=openings.get(x)
        if o is None:
            continue
        t=o.tick
        singles[x,o.was]=base
        differences=what_changed(h.backbone,actual)
        if not differences or not set(differences)<={t,t+1}:
            continue
        assert base["trace"][:t]==actual["trace"][:t]
        u,w=differences.get(t,o.was),differences.get(t+1)
        if w is None:
            f=readfirst(x,o,u,base["result"],actual)
            mem.first.append(f)
            singles[x,u]=actual
            events.append(dict(kind="ordinary_observed",arm=a,case=x,first=u,second=None,receipt=asdict(f)))
        elif u==o.was:
            f=readfirst(x,o,u,base["result"],base)
            assert base["trace"][:t+1]==actual["trace"][:t+1]
            result=Second(x,f.response,w,f.ending,actual["result"])
            mem.second.append(result)
            events.append(dict(kind="ordinary_observed",arm=a,case=x,first=u,second=w,receipt=asdict(result)))
        else:
            lost=bool(base["result"]&~actual["result"])
            pending[x,u]=(w,actual,lost)
            events.append(dict(kind="joint_only",arm=a,case=x,first=u,second=w,original=base["result"],
                               actual=actual["result"],regression=lost))
    return singles,pending


def choose(order,op,book,pending,count):
    groups=[]
    for x in order:
        offers=list(open_questions(x,op[x],book))
        if offers:
            groups.append((x,offers))
    window=[x for x,_ in groups[:count]]
    options=[q for _,group in groups[:count] for q in group]
    for x,group in groups[count:]:
        need=[q for q in group if q.second is None and pending.get((q.root,q.first),(0,0,False))[2]]
        if need:
            window.append(x)
            options+=need
    assessed=[]
    for q in options:
        split=q.second is None and pending.get((q.root,q.first),(0,0,False))[2]
        value=book.ask(q)
        assessed.append((q,value,split))
    q,p,split=max(assessed,key=lambda v:(v[2],v[1]["impact"],v[1]["benefit"]))
    return q,p,split,tuple(window)


def paid(arena,events,a,mem,h,basis,op,c,order,count,singles,pending):
    b=h.backbone
    book=mem.reader(c)
    for slot in range(count):
        q,p,split,window=choose(order,op,book,pending,c["window"])
        contrast=book.reads(q)
        before=book.propose("joint_live",q.opening)
        wr=book.tail("live",book.a[q.root,q.first].response.first,
                     book.a[q.root,q.first].response).action if q.second is not None else None
        events.append(dict(kind="question",arm=a,slot=slot,ideation=asdict(q),local_conflict=split,
                           models=contrast,reading=p,decision_before=before,response_before=wr,window=window))
        x,u,w=q.root,q.first,q.second
        t=q.opening.tick
        fn=ConcreteTrial(b.anchor,b.moves,b,t,u,w)
        trial=execute(arena,events,x,fn,"probe_open" if w is None else "probe_tail",a)
        paired=None
        if w is None:
            orig=basis[x]
            assert orig["trace"][:t]==trial["trace"][:t]
            fact=readfirst(x,q.opening,u,orig["result"],trial)
            mem.first.append(fact)
            singles[x,u]=trial
            if (x,u) in pending:
                earlier,whole,lost=pending.pop((x,u))
                assert whole["trace"][:t+1]==trial["trace"][:t+1] and fact.response is not None
                assert earlier!=fact.response.base_action
                paired=Second(x,fact.response,earlier,fact.ending,whole["result"])
                mem.second.append(paired)
        else:
            f=book.a[x,u]
            assert singles[x,u]["trace"][:t+1]==trial["trace"][:t+1]
            assert trial["trace"][t+1]["at"]["action"]==w
            fact=Second(x,f.response,w,f.ending,trial["result"])
            mem.second.append(fact)
        received=None
        y=fact.ending
        if contrast["old"] is not None:
            received=Comparison(x,contrast["key"],contrast["x"],contrast["old"][y],contrast["recent"][y])
            mem.calibration.append(received)
        book=mem.reader(c)
        after=book.propose("joint_live",q.opening)
        reply_after=book.tail("live",fact.response.first,fact.response).action if w is not None else None
        events.append(dict(kind="observed",arm=a,slot=slot,ideation=asdict(q),fact=asdict(fact),
                           earlier_pair=asdict(paired) if paired else None,
                           comparison=asdict(received) if received else None,decision_after=after,
                           response_after=reply_after))
    return OptionActor(h.anchor,h.moves,h,"joint_live",book)


def describe(p):
    if isinstance(p,OptionActor) and isinstance(p.book,PersistentPractice):
        return dict(kind="persistent_practice",memory_mode=p.book.mode,first=learned_description(p.first),
                    facts=tuple((r.root,r.where.tried) for r in p.book.first),
                    trials=tuple((r.root,r.response.first.tried,r.action) for r in p.book.second),
                    comparison_count=sum(map(len,p.book.weights.by_key.values())))
    return learned_description(p)


def whole(arena,events,a,incumbent,anchor,candidate,starts,seed):
    programs={}
    for k,p in (("current",incumbent),("anchor",anchor),("draft",candidate)):
        if p not in programs.values():
            programs[k]=p
    events.append(dict(kind="programs",arm=a,actors={k:describe(v) for k,v in programs.items()}))
    goals,steps={k:[] for k in programs},{k:0 for k in programs}
    for x in starts:
        for k,p in programs.items():
            r=execute(arena,events,x,p,"panel_"+k,a)
            goals[k].append(r["result"])
            steps[k]+=len(r["trace"])
    priority=list(programs)
    Random(seed*7043).shuffle(priority)
    q=select({k:tuple(s) for k,s in goals.items()},steps,tuple(priority))
    events.append(dict(kind="adopt",arm=a,decision=q,chosen=describe(programs[q["role"]])))
    return programs[q["role"]]


def study(arena,seed,i,source,old,c,donor):
    anchor,h,f,t=restored(source,old,c,donor)
    events=[]
    arms=c["arms"]
    memory={a:Memory(f,t,a) for a in arms}
    current=dict.fromkeys(arms,anchor)
    for wave,world in enumerate(c["worlds"]):
        arena.set_world(world)
        for j in range(c["cycles_per_wave"]):
            cycle=wave*c["cycles_per_wave"]+j
            events.append(dict(kind="cycle",wave=wave,index=cycle,world=world))
            roots_=roots(arena,1010000+1000*cycle,c["zones"],c["ordinary_each"])
            basis,op={},{}
            for x in roots_:
                raw=execute(arena,events,x,h.backbone,"ordinary_basis")
                basis[x]=raw
                opening=addr(h,raw)
                if opening:
                    op[x]=opening
                    real=readfirst(x,opening,opening.was,raw["result"],raw)
                    for mem in memory.values():
                        mem.first.append(real)
                    events.append(dict(kind="reached",case=x,opening=asdict(opening),receipt=asdict(real)))
            schedule=list(op)
            Random(seed*8261+cycle*107).shuffle(schedule)
            prepared={a:ordinary(arena,events,current[a],h,a,memory[a],basis,op) for a in arms}
            legal={}
            for a in arms:
                tmp=memory[a].reader(c)
                legal[a]=sum(len(tuple(open_questions(x,op[x],tmp))) for x in schedule)
            count=min(c["paid_each"],*legal.values())
            events.append(dict(kind="budget",roots=tuple(schedule),count=count,preexisting=legal))
            candidates={}
            for a,mem in memory.items():
                candidates[a]=paid(arena,events,a,mem,h,basis,op,c,schedule,count,*prepared[a])
            starts=roots(arena,1110000+1000*cycle,c["zones"],c["panel_each"])
            for a in arms:
                current[a]=whole(arena,events,a,current[a],anchor,candidates[a],starts,seed+cycle)
        events.append(dict(kind="held_bank",wave=wave,world=world))
        for x in roots(arena,1210000+1000*wave,c["zones"],c["held_each"]):
            execute(arena,events,x,anchor,"held_anchor")
            for a in arms:
                execute(arena,events,x,current[a],"held_live",a)
    return dict(seed=seed,index=i,source=old["source"],previous_seed=old["previous_seed"],events=events,
                final={a:describe(p) for a,p in current.items()},totals=tally(events))


def life(job):
    i,seed,src,old,donor=job
    arena=ChangingArena(seed)
    z=study(arena,seed,i,src,old,C,donor)
    z["worlds"]=arena.archive()
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as f:
        with gzip.open(f,"wt",compresslevel=3,encoding="utf8") as stream:
            json.dump(z,stream,separators=(",",":"),allow_nan=False)
    return z["totals"]


def main():
    OUT.mkdir()
    now,code=time.perf_counter(),1
    pins={}
    totals=Counter()
    try:
        (OUT/"data").mkdir()
        src,prior,catalog,paths,oldpins=snapshot(C)
        paths.extend(HERE/x for x in ("contract.json","MODEL.md","run_305.py","test_305.py"))
        paths.extend((REPO/"src/rfl_revision/__init__.py",V304/"locate_use_304.py"))
        pins={p:digest(REPO/p) for p in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        donors={a:donor_book(catalog,a) for a in {r["ancestor"] for r in prior}}
        jobs=[(i,C["seed_start"]+i,src[r["source"]],r,donors[r["ancestor"]]) for i,r in enumerate(prior)]
        write(OUT/"start.json",dict(contract=C,sources=src,prior=prior,inputs=pins,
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
