"""Propose a new scope from physical feedback, try the action, then run the whole draft."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V306=HERE.parent/"process_feedback_v306"
sys.path.insert(0,str(V306))
from run_306 import C as OLD, V301, ChangingArena, description, digest, donor_book, normalize, restore, roots, study as old_study, write
from run_305 import rr
from audit_305 import ShiftTape
from arena import Session
from rfl_causal_scope import ACTIONS,GOALS,Paired,Reading,fact,new_facts,nominate,prior_of
from rfl_option_opening import OptionActor
from rfl_retention import select
from rfl_sequences import Program

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


@dataclass(frozen=True)
class Patch:
    parent: object
    suffix: object
    moves: tuple
    ungated: bool=False


@dataclass(frozen=True)
class Branch:
    parent: object
    suffix: object
    at: int
    action: int


class Identity:
    def action(self,t,x,base):
        return base


class Pilot:
    """Per-episode plan states; a physical intervention cancels the prior continuation."""
    def __init__(self,p):
        self.p=p
        self.commit=None
        self.next=None
        self.parent=Pilot(p.parent) if isinstance(p,(Patch,Branch)) else None

    def decide(self,t,x,a,prefix):
        p=self.p
        if self.next is not None:
            return self.next.decide(t,x,a,prefix)
        if self.parent is not None:
            a=self.parent.decide(t,x,a,prefix)[0]
            b=None
            if isinstance(p,Branch):
                if t==p.at:
                    b=p.action
            else:
                for move in p.moves:
                    legal=(a==move.idea.action and bool(x[-1]&move.idea.goal)) if p.ungated else move.fits(x,a)
                    if legal:
                        b=move.tried
                        break
            if b is not None:
                self.next=Pilot(p.suffix)
                return b,dict(tick=t,prior=a,action=b)
            return a,None
        if isinstance(p,OptionActor):
            action,event=p.decide(t,x,a,prefix,self.commit)
            if event is not None and event["kind"]=="opening":
                self.commit=event
            return action,None
        if isinstance(p,Program):
            return p.action(t,x,a,prefix),None
        return p.action(t,x,a),None


class Episode(Session):
    def __init__(self,spec,p):
        super().__init__(spec,Identity(),None)
        self.actor=Pilot(p)
        self.events=[]

    def inspect(self):
        pair=super().inspect()
        if pair is None:
            return None
        at,job=pair
        action,event=self.actor.decide(at.t,at.x,at.base,self.trace)
        if event:
            self.events.append(event)
        return replace(at,action=action),job


class Original(ShiftTape):
    def session(self,root,actor):
        q=self.by_root[root][0]
        if q["role"]=="held_live" and q["arm"]=="live":
            self.current=actor
        return super().session(root,actor)


def inherit(z,source,prior,donor):
    tape=Original(z)
    old_study(tape,z["seed"],z["index"],source,prior,OLD,donor)
    assert not tape.ordered and normalize(description(tape.current))==z["final"]["live"]
    original=tape.current
    facts=[]
    for e in z["events"]:
        if e["kind"]=="cycle" and e["wave"]>0:
            break
        if e["kind"]=="run" and (e["role"]=="ordinary_basis" or
             e["arm"]=="live" and e["role"] in ("ordinary_live","probe_open","probe_tail")):
            facts.extend(new_facts(e))
    return original,prior_of(facts)


def describe(p):
    if isinstance(p,Patch):
        return dict(parent=describe(p.parent),moves=tuple(map(asdict,p.moves)),ungated=p.ungated)
    return description(p)


def execute(arena,events,root,actor,role,arm):
    s=Episode(arena.specs[root],actor)
    r=dict(kind="run",case=root,role=role,arm=arm,**asdict(s.finish()),edits=s.events)
    events.append(r)
    return r


class Memory:
    def __init__(self,prior,c,scope):
        self.prior=prior
        self.c=c
        self.scope=scope
        self.facts={}
        self.pairs=[]

    def receive(self,raw):
        self.facts.setdefault(raw["case"],{}).update(dict.fromkeys(new_facts(raw)))

    def reading(self):
        return Reading(self.prior,tuple(f for r in tuple(self.facts.values())[-self.c["recent_roots"]:]
                                       for f in r),self.scope)


def candidates(raw):
    return tuple((s["at"]["t"],tuple(s["at"]["x"]),s["at"]["action"],
                  s["at"]["x"][-1]&~raw["result"]) for s in raw["trace"]
                 if s["at"]["x"][-1]&~raw["result"])


def question(reading,pool):
    use=2 if reading.local else 1
    best=None
    for root,options in pool.items():
        for t,x,a,missing in options:
            p={(b,g):reading.read(x,b,g) for b in ACTIONS for g in GOALS if x[-1]&g}
            for g in GOALS:
                if not missing&g:
                    continue
                other=3^g
                m={}
                for b in ACTIONS:
                    # The other observed objective can disfavor a query, not act as reward.
                    d=tuple(0. for _ in range(3)) if not x[-1]&other else tuple(
                        max(0.,q-w) for w,q in zip(p[a,other],p[b,other]))
                    m[b]=tuple(u-v-c for u,v,c in zip(p[a,g],p[b,g],d))
                flat=max(ACTIONS,key=lambda b:(m[b][1],b==a,-b))
                b=max((b for b in ACTIONS if b!=a),key=lambda b:(m[b][use],-b))
                improve=m[b][use]
                relevant=(b!=flat and improve>0.)
                if use==2:
                    score=(relevant,max(0.,improve-m[b][1]),improve)
                else:
                    score=(False,0.,improve)
                if best is None or score>best[0]:
                    idea=dict(root=root,tick=t,x=x,original=a,alternate=b,target=g,flat=flat,
                              choices=m,reference_forecast=p[a,g],trial_forecast=p[b,g],
                              conjectures=tuple(dict(idea=asdict(h),applies=h.applies(x,k))
                                                for k in (a,b) if (h:=reading.local.get((k,g)))))
                    best=score,idea
    return best[1]


def examine(arena,events,lane,mem,cur,ordinary,pool,n):
    for _ in range(n):
        read=mem.reading()
        q=question(read,pool)
        events.append(dict(kind="question",arm=lane,**q))
        r,t,a,b=q["root"],q["tick"],q["original"],q["alternate"]
        pool.pop(r)
        raw=ordinary[r]
        h=arena.suffix
        ref=execute(arena,events,r,Branch(cur,h,t,a),"contrast_old",lane)
        alt=execute(arena,events,r,Branch(cur,h,t,b),"contrast_new",lane)
        assert ref["trace"][:t]==alt["trace"][:t]==raw["trace"][:t]
        f,g=(fact(r,v["trace"][t]) for v in (ref,alt))
        assert f.x==g.x==q["x"] and (f.action,g.action)==(a,b)
        answer=Paired(f.x,f,g,(ref["result"],alt["result"]))
        events.append(dict(kind="answer",arm=lane,root=r,paired=asdict(answer)))
        mem.pairs.append(answer)
        mem.receive(ref)
        mem.receive(alt)


def whole(arena,events,lane,cur,mem,bank,seed):
    moves=nominate(mem.reading(),mem.pairs,mem.scope)
    draft=Patch(cur,arena.suffix,moves) if moves else None
    variants={"current":cur}
    if draft:
        variants["draft"]=draft
    rows={k:[] for k in variants}
    steps=Counter()
    events.append(dict(kind="programs",arm=lane,actors={k:describe(p) for k,p in variants.items()}))
    for r in bank:
        for k,p in variants.items():
            q=execute(arena,events,r,p,"panel_"+k,lane)
            rows[k].append(q["result"])
            steps[k]+=len(q["trace"])
    priority=list(rows)
    Random(seed).shuffle(priority)
    verdict=select({k:tuple(v) for k,v in rows.items()},dict(steps),priority)
    p=variants[verdict["role"]]
    events.append(dict(kind="adopt",arm=lane,decision=verdict,chosen=describe(p)))
    return p


def study(arena,original,priors,c,seed):
    events=[]
    arms=c["arms"]
    current=dict.fromkeys(arms,original)
    books={a:Memory(priors,c,a=="scope") for a in arms}
    for wave,phase in enumerate(c["worlds"]):
        arena.set_world(phase)
        events.append(dict(kind="cycle",wave=wave,world=phase))
        raw,menu={},{}
        for r in roots(arena,1720000+wave*1000,c["zones"],c["ordinary_each"]):
            for a in arms:
                x=execute(arena,events,r,current[a],"ordinary",a)
                raw.setdefault(a,{})[r]=x
                books[a].receive(x)
        for a in arms:
            menu[a]={r:options for r,x in raw[a].items() if (options:=candidates(x))}
        n=min(c["questions_each"],*(len(x) for x in menu.values()))
        events.append(dict(kind="budget",each=n))
        for a in arms:
            examine(arena,events,a,books[a],current[a],raw[a],menu[a],n)
        bank=roots(arena,1820000+wave*1000,c["zones"],c["panel_each"])
        for a in arms:
            current[a]=whole(arena,events,a,current[a],books[a],bank,seed+wave)
        active=current["scope"]
        ablate=replace(active,ungated=True) if isinstance(active,Patch) else active
        for r in roots(arena,1920000+wave*1000,c["zones"],c["held_each"]):
            execute(arena,events,r,original,"held","anchor")
            for a in arms:
                execute(arena,events,r,current[a],"held",a)
            execute(arena,events,r,ablate,"held","same_moves_ungated")
    counts=Counter()
    for e in events:
        if e["kind"]=="run":
            counts["episodes"]+=1
            counts["steps"]+=len(e["trace"])
            counts[e["arm"]+":"+e["role"]]+=1
    return dict(events=events,worlds=arena.archive(),counts=counts,
                final={k:describe(v) for k,v in current.items()})


def life(job):
    i,s,oldseed,source,prior,donor=job
    with gzip.open(V306/"run1/data"/f"{oldseed}.json.gz","rt",encoding="utf8") as stream:
        data=json.load(stream)
    original,p0=inherit(data,source,prior,donor)
    arena=ChangingArena(s)
    tape=Original(data)
    inherited=next(e for e in reversed(tape.ordered) if e["role"]=="held_live" and e["arm"]=="live")
    # A stored trace verifies the new driver, without new physics or using this holdout as training.
    trace=rr(inherited).trace
    pilot=Pilot(original)
    for j,z in enumerate(trace):
        f=z.at
        assert pilot.decide(j,f.x,f.base,trace[:j])[0]==f.action
    _,h,_,_,_=restore(source,prior,OLD,donor)
    arena.suffix=h.backbone
    r=study(arena,original,p0,C,s)
    r.update(seed=s,index=i,previous_seed=oldseed)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as o:
        with gzip.open(o,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(r,f,separators=(",",":"),allow_nan=False)
    return r["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    started=time.perf_counter()
    totals=Counter()
    code=1
    pins={}
    try:
        assert json.loads((V306/"run1/exit.json").read_bytes())["code"]==0
        assert json.loads((V306/"audit_launch2/exit.json").read_bytes())["code"]==0
        m=json.loads((V306/"run1/start.json").read_bytes())
        catalog=json.loads((V301/"run1/start.json").read_bytes())["prior"]
        prior=m["prior"][:C["life_count"]]
        assert len(prior)==C["life_count"]
        donors={a:donor_book(catalog,a) for a in {r["ancestor"] for r in prior}}
        jobs=[(i,C["seed_start"]+i,OLD["seed_start"]+i,m["sources"][r["source"]],
               r,donors[r["ancestor"]]) for i,r in enumerate(prior)]
        files={*m["inputs"],*(str((V306/"run1/data"/f"{t[2]}.json.gz").relative_to(REPO)) for t in jobs),
               *(str((V306/p).relative_to(REPO)) for p in ("run1/start.json","run1/exit.json","audit_launch2/exit.json")),
               *(str((HERE/p).relative_to(REPO)) for p in ("contract.json","MODEL.md","run_307.py","test_307.py")),
               "src/rfl_causal_scope/__init__.py"}
        pins={q:digest(REPO/q) for q in files}
        assert all(pins[q]==v for q,v in m["inputs"].items())
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(q[:3]) for q in jobs]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for q,result in zip(jobs,pool.map(life,jobs),strict=True):
                totals.update(result)
                print(q[1],result["episodes"],result["steps"],flush=True)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/q)==v for q,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,elapsed=time.perf_counter()-started,
                                   parameter_updates=0,pins=len(pins)))


if __name__=="__main__":
    main()
