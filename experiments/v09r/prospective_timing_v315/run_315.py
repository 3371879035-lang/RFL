"""On-policy timing trials: act now, wait for actual feedback, or do not change."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass,replace
from pathlib import Path
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V314=HERE.parent/"unoffered_actions_v314"
sys.path.insert(0,str(V314))
from run_314 import (C as C314,Drive as Pulse,Plan as PulsePlan,Choice,Runtime,Session,Identity,
                     ChangingArena,H,decode_core,decode_rule,digest,jobs as jobs_314,normalize,read,
                     recover as earlier,roots,rr,select,write)
from rfl_unoffered_actions_v314 import ACTIONS
from rfl_prospective_timing_v315 import BASE,NOW,WAIT,METHODS,Risk,Case,ask,experience,learn


C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def proposal(rules,x,intents,a):
    options=[]
    for b in ACTIONS:
        if b not in intents:
            v=max((p.predict((*x,a,b),()) for r in rules
                   if (p:=r.by_edge.get((a,b))) is not None),default=0.)
            if v>0:
                options.append((v,-b))
    return -max(options)[1] if options else None


@dataclass(frozen=True)
class Layer:
    method: str
    choice: Choice
    risk: Risk | None = None

    def spec(self):
        return dict(method=self.method,choice=asdict(self.choice),points=len(self.risk.rows) if self.risk else 0)


@dataclass(frozen=True)
class Plan:
    base: PulsePlan
    layers: tuple = ()

    def add(self,method,choice,risk=None):
        return Plan(self.base,(*self.layers,Layer(method,choice,risk)))

    def spec(self):
        return dict(base=self.base.spec(),layers=[p.spec() for p in self.layers])


class Drive:
    def __init__(self,drivers,plan,proposals):
        self.base=Pulse(drivers,plan.base)
        self.layers=plan.layers
        self.proposals=proposals
        self.state=[None]*len(self.layers)
        self.log=[]

    def act(self,t,x,base,trace):
        a=self.base.act(t,x,base,trace)
        old=self.base.log[-1]
        readings,moves=[],[]
        if x[-1] and not old["pulses"] and any(s in (None,WAIT) for s in self.state):
            b=proposal(self.proposals,x,old["intents"],a)
            if b is not None:
                for i,p in enumerate(self.layers):
                    w=self.state[i]
                    if w in (BASE,NOW):
                        continue
                    if w is None:
                        r=p.risk.read(x,a) if p.risk is not None else None
                        view=(*x,a,b) if r is None else (*x,a,b,r)
                        w=p.choice.read(view)
                        readings.append((i,a,b,w,r))
                        self.state[i]=w
                        if w!=NOW:
                            continue
                    moves.append((i,a,b))
                    self.state[i]=NOW
                    a=b
                    break
        self.log.append(dict(old,decisions=readings,timed=moves))
        return a


class Episode(Session):
    def __init__(self,spec,programs,plan,proposals):
        super().__init__(spec,Identity(),None)
        self.drive=Drive((Runtime(p) for p in programs),plan,proposals)

    def inspect(self):
        v=super().inspect()
        if v is not None:
            x,j=v
            return replace(x,action=self.drive.act(x.t,x.x,x.base,self.trace)),j
        return None


def execute(arena,events,r,programs,plan,proposals,role):
    e=Episode(arena.specs[r],programs,plan,proposals)
    end=asdict(e.finish())
    row=dict(kind="run",role=role,case=r,route=e.drive.log,fork=e.drive.base.core.fork,**end)
    events.append(row)
    return row


def mark(row,layer,field="decisions"):
    return next(((t,*d[1:]) for t,r in enumerate(row["route"]) for d in r[field] if d[0]==layer),None)


def real_case(old,now,layer):
    m=mark(now,layer)
    a,b=old["trace"],now["trace"]
    if m is None:
        assert a==b and old["result"]==now["result"]
        return None
    t,u,v,mode,_=m
    assert old["case"]==now["case"] and mode==NOW
    assert a[:t]==b[:t] and a[t]["at"]["x"]==b[t]["at"]["x"]
    assert (a[t]["at"]["action"],b[t]["at"]["action"])==(u,v)
    assert v not in now["route"][t]["intents"]
    return Case(now["case"],tuple(b[t]["at"]["x"]),u,v,(old["result"],now["result"],None))


def verify_wait(old,now,wait,layer):
    start,u,v,_,_=mark(now,layer)
    w=mark(wait,layer)
    assert w==(start,u,v,WAIT,None)
    q=mark(wait,layer,"timed")
    t=q[0] if q is not None else len(old["trace"])
    a,b=old["trace"],wait["trace"]
    assert a[:t]==b[:t]
    if q is None:
        assert a==b and old["result"]==wait["result"]
    else:
        assert t>start and a[t]["at"]["x"]==b[t]["at"]["x"]
        assert (a[t]["at"]["action"],b[t]["at"]["action"])==q[1:]
        assert q[-1] not in wait["route"][t]["intents"]
    return q


def batch(arena,events,programs,plans,proposals,items,tag):
    outcomes,steps={},{}
    for label,p in plans.items():
        rows=[execute(arena,events,r,programs,p,proposals,tag+label) for r in items]
        outcomes[label]=tuple(r["result"] for r in rows)
        steps[label]=sum(len(r["trace"]) for r in rows)
    return outcomes,steps


def recover(i,*args):
    programs,base,tag,_,parent=earlier(i,*args)
    z=read(V314/"run1/data"/f"{C314['seed_start']+i}.json.gz")
    assert z["initial"]==tag and z["source_seed"]==parent
    ordinary=[]
    for e in z["events"]:
        if e.get("role")=="ordinary":
            ordinary.extend(experience(e))
        elif e["kind"]=="drafts":
            models=e["plans"]
            assert models["current"]==base.spec()
        elif e["kind"]=="adopt":
            sel=models[e["decision"]["role"]]
            base=PulsePlan(decode_core(sel["core"]),tuple(map(decode_rule,sel["layers"])))
            tag=e["chosen"]
    assert tag==z["final"]
    proposals=tuple(decode_rule(models[m]["layers"][-1]) for m in ("hypothesis","coverage"))
    last=next(e for e in reversed(z["events"]) if e.get("role")=="held_installed")
    drive=Pulse((Runtime(p) for p in programs),base)
    trace=rr(last).trace
    assert all(drive.act(t,v.at.x,v.at.base,trace[:t])==v.at.action for t,v in enumerate(trace))
    assert normalize(drive.log)==last["route"]
    return programs,Plan(base),tag,proposals,ordinary,z["seed"]


def banks(arena,w,c):
    return tuple(roots(arena,o+1000*w,c["zones"],c[k]) for o,k in
                 ((4120000,"ordinary_each"),(4220000,"panel_each"),(4320000,"held_each")))


def draft_plans(base,views,risk):
    return {m:base.add(m,p,risk if m=="risk" else None) for m,p in views.items()}


def study(arena,programs,anchor,initial,proposals,warm,c,seed):
    token=initial
    installed=anchor
    history=list(warm)
    cases={}
    events=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        practice,panel,held=banks(arena,w,c)
        events.append(dict(kind="cycle",wave=w,world=world,current=token,case_roots=len(cases),
                           practice=practice,panel=panel,held=held,ordinary_points=len(history)))
        i=len(installed.layers)
        now=installed.add("fixed_now",Choice(NOW))
        wait=installed.add("fixed_wait",Choice(WAIT))
        actual={}
        pool={}
        for r in practice:
            a=execute(arena,events,r,programs,installed,proposals,"ordinary")
            b=execute(arena,events,r,programs,now,proposals,"scheduled_now")
            actual[r]=(a,b)
            history.extend(experience(a))
            if (row:=real_case(a,b,i)) is not None:
                cases[r]=row
                if row.possible():
                    pool[r]=row
        risk=Risk(history,c["neighbors"])
        for k in range(c["questions"]):
            v=ask(cases.values(),pool.values(),risk,c,seed+100*w+k)
            if v is None:
                break
            q,pred=v
            a,b=actual[q.root]
            events.append(dict(kind="question",case=asdict(q),predictions=pred,
                               ordinary_lost=bool(q.x[-1]&(
                                    int(a["trace"][q.x[0]]["missed"])+2*int(a["trace"][q.x[0]]["damaged"]))),
                               risk=risk.read(q.x,q.original,q.root)))
            trial=execute(arena,events,q.root,programs,wait,proposals,"trial_wait")
            hit=verify_wait(a,b,trial,i)
            cases[q.root]=replace(q,results=(*q.results[:2],trial["result"]))
            events.append(dict(kind="answer",case=asdict(cases[q.root]),deferred=hit))
            del pool[q.root]
        p,scores=learn(cases.values(),risk,c)
        drafts=draft_plans(installed,p,risk)
        plans={"current":installed,**drafts}
        names={"current":token,**{key:f"{seed}:{w}:{key}" for key in METHODS}}
        events.append(dict(kind="drafts",plans={m:v.spec() for m,v in plans.items()},
                           tokens=names,info=scores))
        vals,paid=batch(arena,events,programs,plans,proposals,panel,"panel_")
        decision=select(vals,paid,(*METHODS,"current"))
        r=decision["role"]
        installed,token=plans[r],names[r]
        if r!="current":
            cases={}
        events.append(dict(kind="adopt",chosen=token,decision=decision))
        batch(arena,events,programs,dict(anchor=anchor,base=plans["current"],installed=installed,**drafts),
              proposals,held,"held_")
    counts=Counter()
    for r in events:
        if r["kind"]=="run":
            counts.update({r["role"]:1,"episodes":1,"steps":len(r["trace"])})
    return dict(events=events,worlds=arena.archive(),counts=counts,initial=initial,final=token,
                warm_points=len(warm),proposals=normalize([[asdict(p) for p in q.patterns] for q in proposals]))


def jobs():
    return [(i,C["seed_start"]+i,*args) for i,_,*args in jobs_314()]


def life(job):
    i,s,*args=job
    programs,anchor,initial,proposals,warm,source=recover(i,*args)
    z=study(ChangingArena(s),programs,anchor,initial,proposals,warm,C,s)
    z.update(index=i,seed=s,source_seed=source)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as gz:
            json.dump(z,gz,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    began=time.perf_counter()
    pins={}
    totals=Counter()
    code=1
    try:
        assert H==14
        for f in ("run1/exit.json","review_launch2/exit.json"):
            assert json.loads((V314/f).read_bytes())["code"]==0
        prev=json.loads((V314/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(prev["seeds"])
        pins={k:digest(REPO/k) for k in prev["inputs"]}
        assert pins==prev["inputs"]
        paths=[*(V314/f for f in ("run1/start.json","run1/exit.json","review_launch2/exit.json")),
               *(V314/"run1/data"/f"{C314['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/f for f in ("run_315.py","test_315.py","MODEL.md","contract.json")),
               REPO/"src/rfl_prospective_timing_v315/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],contract=C,inputs=pins))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,counts in zip(work,pool.map(life,work),strict=True):
                totals.update(counts)
                print(j[1],counts["episodes"],counts["steps"],flush=True)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,elapsed=time.perf_counter()-began,totals=totals,
                                   pins=len(pins),parameter_updates=0))


if __name__=="__main__":
    main()
