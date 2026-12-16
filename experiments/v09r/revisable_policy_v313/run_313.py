"""Actual feedback-directed transfers, with physical comparison and adoption."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import gzip
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V312 = HERE.parent/"ordinary_feedback_v312"
sys.path.insert(0,str(V312))
from run_312 import (C as OLD312,OLD311,OLD310,OLD309,OLD308,OLD307,OLD,
                     V311,V310,V309,V308,V307,V306,V301,ChangingArena,Choice,
                     decode,digest,donor_book,inherit,normalize,portfolio_310,read,
                     reconstruct,recover_309,restore,roots,rr,select,write)
from run_310 import Runtime,Identity
from arena import Session
from dispatch import H
from rfl_revisable_policy_v313 import MODES,Fact,history,edge,questions,bound_from_success,learn,ask
from rfl_whole_program_choice_v311 import frame


C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"


@dataclass(frozen=True)
class Plan:
    choice: Choice
    layers: tuple = ()

    def extend(self,rule):
        return Plan(self.choice,(*self.layers,rule))

    def spec(self):
        return normalize(dict(choice=asdict(self.choice),
                              layers=[[asdict(p) for p in r.patterns] for r in self.layers]))


class Drive:
    def __init__(self,drivers,plan,trial=None):
        self.drivers = tuple(drivers)
        self.plan,self.trial = plan,trial
        self.fork,self.first,self.forced = None,0,None
        self.latched = [None]*len(plan.layers)
        self.log = []

    def act(self,t,x,base,prefix):
        a = tuple(p.act(t,x,base,prefix)[0] for p in self.drivers)
        past = history(prefix)
        if self.fork is None and len(set(a))>1:
            self.fork = t
            self.first = self.plan.choice.read(frame(x,prefix,a))
        member = self.first
        changes = []
        if self.fork is not None and t>self.fork:
            for i,rule in enumerate(self.plan.layers):
                if self.latched[i] is not None:
                    member = self.latched[i]
                elif x[-1] and (p:=rule.route(x,past,a,member)) is not None:
                    changes.append((i,member,p.target,p.axis))
                    self.latched[i] = member = p.target
            q = self.trial
            if q is not None and t==q.tick:
                assert member==q.start and a[member]!=a[q.target]
                assert q.state==edge(x,a,member,q.target) and q.past==past
                self.forced = q.target
                changes.append((-1,member,q.target,-1))
            if self.forced is not None:
                member = self.forced
        self.log.append(dict(member=member,intents=a,switches=tuple(changes)))
        return a[member]


class Episode(Session):
    def __init__(self,spec,programs,plan,trial=None):
        super().__init__(spec,Identity(),None)
        self.drive = Drive((Runtime(p) for p in programs),plan,trial)

    def inspect(self):
        x = super().inspect()
        if x is not None:
            at,job = x
            action = self.drive.act(at.t,at.x,at.base,self.trace)
            return replace(at,action=action),job
        return None


def execute(arena,events,root,programs,plan,role,trial=None):
    p = Episode(arena.specs[root],programs,plan,trial)
    end = asdict(p.finish())
    row = dict(kind="run",role=role,case=root,fork=p.drive.fork,
               route=p.drive.log,**end)
    events.append(row)
    return row


def check_answer(old,new,q):
    t = q.tick
    a,b = old["trace"],new["trace"]
    assert old["case"]==new["case"]==q.root and old["fork"]==new["fork"]<t
    assert a[:t]==b[:t] and old["route"][:t]==new["route"][:t]
    assert a[t]["at"]["x"]==b[t]["at"]["x"] and a[t]["at"]["action"]!=b[t]["at"]["action"]
    assert old["route"][t]["intents"]==new["route"][t]["intents"]
    assert (-1,q.start,q.target,-1) in tuple(map(tuple,new["route"][t]["switches"]))
    assert all(r["member"]==q.target for r in new["route"][t:])
    return Fact(q,old["result"],new["result"])


def batch(arena,events,programs,plans,targets,tag):
    goals,steps = {},{}
    for role,plan in plans.items():
        rows = [execute(arena,events,r,programs,plan,tag+role) for r in targets]
        goals[role] = tuple(v["result"] for v in rows)
        steps[role] = sum(len(r["trace"]) for r in rows)
    return goals,steps


def recover(parent,programs):
    a,token = None,parent["initial"]
    for e in parent["events"]:
        if e["kind"]=="models":
            models,tokens = e["choices"],e["tokens"]
            assert token==tokens["current"]
            if a is not None:
                assert asdict(a)==models["current"]
        elif e["kind"]=="adopt":
            name=e["decision"]["role"]
            a,token = Choice(**models[name]),tokens[name]
            assert token==e["chosen"]
    assert a is not None and token==parent["final"]
    p = Plan(a)
    actual = next(e for e in reversed(parent["events"]) if e.get("role")=="held_installed")
    trace=rr(actual).trace
    controller=Drive((Runtime(i) for i in programs),p)
    assert all(controller.act(j,v.at.x,v.at.base,trace[:j])==v.at.action for j,v in enumerate(trace))
    assert controller.fork==(actual["fork"]["tick"] if actual["fork"] else None)
    return p,token


def load_programs(i,source,meta,donor):
    a=read(V306/"run1/data"/f"{OLD['seed_start']+i}.json.gz")
    b=read(V307/"run2/data"/f"{OLD307['seed_start']+i}.json.gz")
    c=read(V308/"run1/data"/f"{OLD308['seed_start']+i}.json.gz")
    d=read(V309/"run1/data"/f"{OLD309['seed_start']+i}.json.gz")
    e=read(V310/"run1/data"/f"{OLD310['seed_start']+i}.json.gz")
    f=read(V311/"run1/data"/f"{OLD311['seed_start']+i}.json.gz")
    g=read(V312/"run1/data"/f"{OLD312['seed_start']+i}.json.gz")
    assert g["source_seed"]==f["seed"] and f["source_seed"]==e["seed"] and e["source_seed"]==d["seed"]
    original,_=inherit(a,source,meta,donor)
    suffix=restore(source,meta,OLD,donor)[1].backbone
    p=decode(original,suffix,b["final"]["scope"])
    programs,menu,orig,_=portfolio_310(*recover_309(*reconstruct(p,suffix,b,c),d),e)
    assert list(menu)==g["menu"] and list(orig)==g["source_roles"]
    return programs,g


def ranges(arena,w,c):
    a = roots(arena,3520000+1000*w,c["zones"],c["ordinary_each"])
    b = roots(arena,3620000+1000*w,c["zones"],c["panel_each"])
    d = roots(arena,3720000+1000*w,c["zones"],c["held_each"])
    return a,b,d


def study(arena,programs,anchor,initial,c,seed):
    installed,token=anchor,initial
    events,book=[],[]
    for w,phase in enumerate(c["worlds"]):
        arena.set_world(phase)
        practice,panel,held=ranges(arena,w,c)
        events.append(dict(kind="cycle",wave=w,world=phase,current=token,book_roots=len(book),
                           practice=practice,panel=panel,held=held))
        ordinary={r:execute(arena,events,r,programs,installed,"ordinary") for r in practice}
        pool=[]
        for row in ordinary.values():
            pool.extend(questions(row))
            bound=bound_from_success(row,seed)
            if bound:
                book.append(bound)
                events.append(dict(kind="bound",fact=asdict(bound)))
        for k in range(c["questions"]):
            pick=ask(pool,book,seed+100*w+k)
            if pick is None:
                break
            q,prior=pick
            events.append(dict(kind="question",query=asdict(q),predictions=prior))
            real=execute(arena,events,q.root,programs,installed,"trial",q)
            f=check_answer(ordinary[q.root],real,q)
            book.append(f)
            events.append(dict(kind="answer",fact=asdict(f)))
            pool=[p for p in pool if p.root!=q.root]
        candidates={m:installed.extend(learn(book,m)) for m in MODES}
        plans={"current":installed,**candidates}
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",plans={m:v.spec() for m,v in plans.items()},
                           tokens=names))
        values,costs=batch(arena,events,programs,plans,panel,"panel_")
        verdict=select(values,costs,(*MODES,"current"))
        name=verdict["role"]
        installed,token=plans[name],names[name]
        if name!="current":
            book=[]
        events.append(dict(kind="adopt",decision=verdict,chosen=token))
        batch(arena,events,programs,dict(anchor=anchor,base=plans["current"],
                                       installed=installed,**candidates),held,"held_")
    totals=Counter()
    for e in events:
        if e["kind"]=="run":
            totals.update({"episodes":1,"steps":len(e["trace"]),e["role"]:1})
    return dict(events=events,worlds=arena.archive(),counts=totals,final=token,initial=initial)


def life(job):
    i,s,source,meta,donor=job
    programs,parent=load_programs(i,source,meta,donor)
    p,tag=recover(parent,programs)
    row=study(ChangingArena(s),programs,p,tag,C,s)
    row.update(seed=s,index=i,source_seed=parent["seed"],menu=parent["menu"])
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as gz:
            json.dump(row,gz,separators=(",",":"),allow_nan=False)
    return row["counts"]


def jobs():
    prior=json.loads((V306/"run1/start.json").read_bytes())
    catalog=json.loads((V301/"run1/start.json").read_bytes())["prior"]
    rows=prior["prior"][:C["life_count"]]
    assert len(rows)==C["life_count"]
    donors={k:donor_book(catalog,k) for k in {m["ancestor"] for m in rows}}
    return [(i,C["seed_start"]+i,prior["sources"][m["source"]],m,donors[m["ancestor"]])
             for i,m in enumerate(rows)]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    began=time.perf_counter()
    totals=Counter()
    pins={}
    code=1
    try:
        assert H==14
        for q in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V312/q).read_bytes())["code"]==0
        old=json.loads((V312/"run1/start.json").read_bytes())
        work=jobs()
        assert len(old["seeds"])==len(work)
        pins={k:digest(REPO/k) for k in old["inputs"]}
        assert pins==old["inputs"]
        paths=[*(V312/q for q in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V312/"run1/data"/f"{OLD312['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/q for q in ("run_313.py","test_313.py","contract.json","MODEL.md")),
               REPO/"src/rfl_revisable_policy_v313/__init__.py"]
        pins.update((str(f.relative_to(REPO)),digest(f)) for f in paths)
        write(OUT/"start.json",dict(contract=C,seeds=[list(j[:2]) for j in work],inputs=pins))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for job,counts in zip(work,pool.map(life,work),strict=True):
                print(job[1],counts["episodes"],counts["steps"],flush=True)
                totals.update(counts)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==h for k,h in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,elapsed=time.perf_counter()-began,
                                   parameter_updates=0,pins=len(pins)))


if __name__=="__main__":
    main()
