
"""Acquire two complete real paths for rival explanations of the time to act."""
from collections import Counter, defaultdict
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
V326=HERE.parent/"duel_followup_v326"
sys.path.insert(0,str(V326))
import run_326 as old
from run_326 import (ACTIONS, Book as EarlierBook, Brain, Entry, Identity, Model, Rehearsal,
                     Session, Site, Trio, ChangingArena, answer, batch, bits, digest,
                     normalize, read, response, roots, rr, select, shared_prefix, visited, write)
from rfl_reopen_on_evidence_v327 import Book, Frame, Question, Trial, log_evidence

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
MODES=("one","clock","live","even","learned","coverage")
ARMS=("active","cover")
PRIORITY=("one","clock","live","even","coverage","learned","current")


def recover(i,*args):
    ps,plan,tag,p,v,f,prior,parent=old.recover(i,*args)
    raw=read(old.OUT/"data"/f"{old.C['seed_start']+i}.json.gz")
    assert (raw["initial"],raw["source_seed"])==(tag,parent)
    m=Model(v,f)
    arms={a:[] for a in old.ARMS}
    for n in raw["events"]:
        k,r=n["kind"],n.get("role")
        if k=="cycle":
            assert n["token"]==tag
            depth=len(plan.layers)
            practice=[]
        elif r in ("ordinary","diagnose_current"):
            m.learn(visited(n,depth))
        elif k=="first_fact":
            m.hear(answer(n["fact"]))
        elif k=="duel":
            z=n["record"]
            arms[n["arm"]].append(Trio(old.next_from(z["next"]),tuple(z["pair"]),
                                        tuple(z["outcomes"]),tuple(z["steps"])))
        elif k=="rehearsal":
            z=n["body"]
            practice.append(Rehearsal(bits(z["site"]),z["proposal"],tuple(z["results"]),tuple(z["steps"])))
        elif k=="drafts":
            specs=n["plans"]
            assert normalize(plan.spec())==specs["current"]
            brain=Brain(m.view,{a:EarlierBook(prior,arms[a]) for a in old.ARMS},Entry(practice))
        elif k=="adopt":
            mode=n["decision"]["role"]
            if mode!="current":
                plan=plan.add(old.Layer(mode,brain))
                assert normalize(plan.spec())==specs[mode]
                m,prior,arms=Model(),(),{a:[] for a in old.ARMS}
            tag=n["chosen"]
    assert tag==raw["final"]
    q=next(n for n in reversed(raw["events"]) if n.get("role")=="held_installed")
    d=old.Drive(q["case"],ps,plan,p)
    truth=rr(q).trace
    for t,s in enumerate(truth):
        assert d.act(t,s.at.x,s.at.base,truth[:t])==s.at.action
    assert normalize(d.route)==q["route"] and d.fork==q["fork"]
    return ps,Plan(plan),tag,p,raw["seed"]


@dataclass(frozen=True)
class Layer:
    mode: str
    book: Book | None = None
    tick: int = -1
    forced: int = -1

    def spec(self):
        return dict(mode=self.mode,trials=len(self.book.trials) if self.book is not None else None,
                    natural=sum(map(sum,self.book.nominals.values())) if self.book is not None else None,
                    tick=self.tick,forced=self.forced)


@dataclass(frozen=True)
class Plan:
    prior: object
    layers: tuple=()

    def add(self,t):
        return Plan(self.prior,(*self.layers,t))

    def spec(self):
        return dict(prior=self.prior.spec(),layers=[x.spec() for x in self.layers])


def site(root,t,x,a,previous):
    if isinstance(previous,dict):
        at=previous["at"]
        return Site(root,t,(*at["x"],at["action"],*response(previous)),tuple(x),a)
    return Site(root,t,(*previous.at.x,previous.at.action,*response(previous)),tuple(x),a)


class Drive:
    def __init__(self,root,ps,plan,p):
        self.root=root
        self.old=old.Drive(root,ps,plan.prior,p)
        self.layers=plan.layers
        self.origin={}
        self.finished=set()
        self.route=[]

    @property
    def fork(self):
        return self.old.fork

    def act(self,t,x,base,trace):
        a=self.old.act(t,x,base,trace)
        low=self.old.route[-1]
        free=low["free"] and not any(d["reserved"] for d in low["decisions"])
        occupied=not free
        seen,talk=[],[]
        for i,L in enumerate(self.layers):
            if occupied or i in self.finished:
                continue
            seen.append((i,a))
            if L.mode=="scan" or (L.mode=="fixed" and L.tick!=t):
                continue
            s=site(self.root,t,x,a,trace[-1])
            o=self.origin.setdefault(i,s)
            belief=None
            if L.mode=="fixed":
                b=L.forced
            else:
                mode="learned" if L.mode in ("one","coverage") else L.mode
                b,guess,z=L.book.propose(Frame(o,s),mode)
                belief=(guess,z.clock_value,z.live_value,z.trust,z.count)
            chosen=a if b is None else b
            assert b!=a
            talk.append(dict(layer=i,at=t,origin=o.tick,before=a,action=chosen,belief=belief,
                             reserved=b is not None))
            if b is not None or L.mode=="one":
                self.finished.add(i)
            if b is not None:
                a=b
                occupied=True
        self.route.append(dict(prior=low,free=free,seen=seen,talk=talk))
        return a


class Episode(Session):
    def __init__(self,w,r,ps,plan,p):
        super().__init__(w,Identity(),None)
        self.drive=Drive(r,ps,plan,p)

    def inspect(self):
        z=super().inspect()
        if z is not None:
            s,j=z
            return replace(s,action=self.drive.act(s.t,s.x,s.base,self.trace)),j
        return None


def execute(arena,e,r,ps,plan,p,role):
    z=Episode(arena.specs[r],r,ps,plan,p)
    done=z.finish()
    row=dict(kind="run",case=r,role=role,route=z.drive.route,fork=z.drive.fork,**asdict(done))
    e.append(row)
    return row


def frames(row,depth):
    trace=row["trace"]
    reached=tuple(site(row["case"],t,trace[t]["at"]["x"],a,trace[t-1])
                  for t,r in enumerate(row["route"]) for i,a in r["seen"] if i==depth)
    return tuple(Frame(reached[0],s) for s in reached)


def learn_natural(nominal,z,points):
    for f in points:
        assert z["result"]&~f.now.current[-1]==0
        nominal[f.nominal][z["result"]]+=1


def collect(events,base,points,books,origin,run,order):
    schedules={a:books[a].ask(points,a,order) for a in ARMS}
    if schedules["active"] is None:
        assert schedules["cover"] is None
        events.append(dict(kind="unresolved",root=base["case"],source=origin,reached=len(points)))
        return None
    assert schedules["cover"] is not None
    pre={a:tuple(books[a].forecast(q) for q in pair) for a,(pair,_) in schedules.items()}
    events.append(dict(kind="question",root=base["case"],source=origin,
                arms={a:dict(early=asdict(pair[0]),late=asdict(pair[1]),criterion=why,
                             forecasts=[(p.clock,p.live) for p in pre[a]],
                             previous=[(books[a].propose(q.frame,"learned")[0],v.trust)
                                       for q,v in zip(pair,pre[a],strict=True)])
                      for a,(pair,why) in schedules.items()}))
    cases=sorted({q for pair,_ in schedules.values() for q in pair},
                 key=lambda q:(q.frame.now.tick,q.action))
    observed={}
    for q in cases:
        t=q.frame.now.tick
        row=run(t,q.action)
        shared_prefix(base,row,t)
        assert base["trace"][t]["at"]["action"]==q.frame.now.action!=q.action==row["trace"][t]["at"]["action"]
        observed[q]=row
    learned={}
    for a,(pair,_) in schedules.items():
        replies=tuple(Trial(q,base["result"],observed[q]["result"],
                      (len(base["trace"]),len(observed[q]["trace"])),(p.clock,p.live))
                      for q,p in zip(pair,pre[a],strict=True))
        learned[a]=replies
        events.append(dict(kind="reply",root=base["case"],source=origin,arm=a,
                     trials=[asdict(r) for r in replies],log_evidence=[log_evidence(r) for r in replies]))
    return learned


def banks(arena,w,c):
    return tuple(roots(arena,k+1000*w,c["zones"],c[l]) for k,l in (
        (9420000,"ordinary_each"),(9520000,"diagnostic_each"),(9620000,"panel_each"),(9720000,"held_each")))


def study(arena,ps,anchor,tag,p,c,seed,run=execute):
    installed,token=anchor,tag
    events=[]
    nominals=defaultdict(lambda:[0,0,0,0])
    trials={a:[] for a in ARMS}
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,diagnostic,panel,held=banks(arena,w,c)
        rng=Random(seed+100*w)
        assigned=tuple(rng.sample(diagnostic,c["planned"]))
        depth=len(installed.layers)
        events.append(dict(kind="cycle",wave=w,world=world,token=token,ordinary=ordinary,
                           diagnostic=diagnostic,scheduled=assigned,panel=panel,held=held))
        scan=installed.add(Layer("scan"))
        for r in ordinary:
            z=run(arena,events,r,ps,scan,p,"ordinary")
            learn_natural(nominals,z,frames(z,depth))
        known={r:run(arena,events,r,ps,scan,p,"diagnose_current") for r in diagnostic}
        reached={r:frames(z,depth) for r,z in known.items()}
        candidates=[r for r in diagnostic if r not in assigned and known[r]["result"]!=3]
        rng.shuffle(candidates)
        books={a:Book(nominals,trials[a]) for a in ARMS}
        for source,pool in (("scheduled",assigned),("after_failure",candidates[:c["after_failure"]])):
            for r in pool:
                def do(t,b):
                    q=installed.add(Layer("fixed",tick=t,forced=b))
                    return run(arena,events,r,ps,q,p,f"trial_{t}_{b}")
                ans=collect(events,known[r],reached[r],books,source,do,rng.sample(ACTIONS,len(ACTIONS)))
                if ans is not None:
                    for a,replies in ans.items():
                        trials[a].extend(replies)
                        books[a]=Book(nominals,trials[a])
                    decisions={a:tuple((books[a].propose(x.question.frame,"learned")[0],
                                        books[a].forecast(x.question).trust)
                                       for x in ans[a]) for a in ARMS}
                    events.append(dict(kind="updated",root=r,recommendations=decisions))
        # Only after questions are committed is this batch's ordinary terminal
        # feedback made available to either head.
        for r,z in known.items():
            learn_natural(nominals,z,reached[r])
        books={a:Book(nominals,trials[a]) for a in ARMS}
        drafts={"current":installed,**{m:installed.add(Layer(m,books["cover" if m=="coverage" else "active"]))
                                        for m in MODES}}
        tags={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",tokens=tags,plans={m:q.spec() for m,q in drafts.items()}))
        delivered,paid=batch(run,arena,events,ps,drafts,p,panel,"panel_")
        picked=select(delivered,paid,PRIORITY)
        role=picked["role"]
        installed,token=drafts[role],tags[role]
        if role!="current":
            nominals=defaultdict(lambda:[0,0,0,0])
            trials={a:[] for a in ARMS}
        events.append(dict(kind="adopt",decision=picked,chosen=token))
        batch(run,arena,events,ps,dict(drafts,installed=installed),p,held,"held_")
    counts=Counter()
    for z in events:
        if z["kind"]=="run":
            counts.update({z["role"]:1,"episodes":1,"steps":len(z["trace"])})
    return dict(initial=tag,final=token,worlds=arena.archive(),events=events,counts=counts)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in old.jobs()]


def life(job):
    i,n,*args=job
    ps,base,tag,p,source=recover(i,*args)
    row=study(ChangingArena(n),ps,base,tag,p,C,n)
    row.update(index=i,seed=n,source_seed=source)
    with (OUT/"data"/f"{n}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as stream:
            json.dump(row,stream,separators=(",",":"),allow_nan=False)
    return row["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    counts,pins,code=Counter(),{},1
    try:
        for k in ("run1/exit.json","recount1/exit.json","entry1/exit.json"):
            assert json.loads((V326/k).read_bytes())["code"]==0
        last=json.loads((old.OUT/"start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(last["seeds"])
        pins={k:digest(REPO/k) for k in last["inputs"]}
        assert pins==last["inputs"]
        extra=[*(V326/k for k in ("run1/start.json","run1/exit.json","recount1/exit.json","entry_readout.json")),
               *(old.OUT/"data"/f"{old.C['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/k for k in ("run_327.py","test_327.py","MODEL.md","contract.json")),
               REPO/"src/rfl_reopen_on_evidence_v327/__init__.py"]
        pins.update((str(q.relative_to(REPO)),digest(q)) for q in extra)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],contract=C,inputs=pins))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                counts.update(n)
                print(j[1],n["episodes"],n["steps"],flush=True)
        assert counts["episodes"]<=C["max_episodes"] and counts["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=counts,pins=len(pins),parameter_updates=0,
                                  elapsed=time.perf_counter()-t))


if __name__=="__main__":
    main()
