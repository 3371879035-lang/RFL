"""Learn the whole value of real continuations with and without a disruptive probe."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass,replace
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V320=HERE.parent/"live_probe_v320"
sys.path.insert(0,str(V320))
from run_320 import (C as C320,Drive as Earlier,Layer as EarlierLayer,ChangingArena,H,
                     Session,Identity,proposal,digest,read,recover as v319,jobs as old_jobs,
                     direct_fact as old_direct,roots,rr,select,write,normalize,batch,shared_prefix)
from rfl_live_probe_v320 import ACTIONS,Answer,Direct,Memory,Offer,response
from rfl_natural_feedback_v321 import DRAFTS,MODES,KEEP,Practice,Experience,Route

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def recovery_of_answer(d):
    return Answer(d["root"],tuple(d["frame"]),d["probe"],
                  tuple(d["reply"]) if d["reply"] is not None else None,d["reference"],d["alone"],
                  tuple(d["after"]) if d["after"] is not None else None)


def recover(i,*args):
    ps,plan,tag,proposed,parent=v319(i,*args)
    previous=read(V320/"run1/data"/f"{C320['seed_start']+i}.json.gz")
    assert (previous["initial"],previous["source_seed"])==(tag,parent)
    mem={m:Memory() for m in ("active","coverage")}
    for e in previous["events"]:
        kind,role=e["kind"],e.get("role")
        if kind=="cycle":
            assert e["token"]==tag
            dev={}
            depth=len(plan.layers)
        elif role=="dev_current":
            dev[e["case"]]=e
        elif role=="dev_old":
            b=next(s["offer"]["action"] for r in e["route"] for s in r["moves"]
                   if s["layer"]==depth and s["stage"]=="entry")
            row=old_direct(dev[e["case"]],e,depth,b)
            for m in mem.values():
                m.add_direct(row)
        elif kind=="receipt":
            for m in (mem if e["arm"]=="shared" else (e["arm"],)):
                mem[m].hear(recovery_of_answer(e["fact"]))
        elif kind=="drafts":
            drafts=e["plans"]
            assert drafts["current"]==plan.spec()
        elif kind=="adopt":
            m=e["decision"]["role"]
            if m!="current":
                plan=plan.add(EarlierLayer(m,mem["coverage" if m=="coverage" else "active"].view))
                assert plan.spec()==drafts[m]
                mem={a:Memory() for a in ("active","coverage")}
            tag=e["chosen"]
    assert previous["final"]==tag
    actual=next(r for r in reversed(previous["events"]) if r.get("role")=="held_installed")
    d=Earlier(ps,plan,proposed)
    tape=rr(actual).trace
    assert all(d.act(t,o.at.x,o.at.base,tape[:t])==o.at.action for t,o in enumerate(tape))
    assert normalize(d.route)==actual["route"]
    return ps,Plan(plan),tag,proposed,previous["seed"]


@dataclass(frozen=True)
class Layer:
    mode: str
    route: Route | None = None
    force: Offer | None = None

    def spec(self):
        return dict(mode=self.mode,route=self.route.spec() if self.route is not None else None,
                    force=asdict(self.force) if self.force is not None else None)


@dataclass(frozen=True)
class Plan:
    prior: object
    layers: tuple = ()

    def add(self,L):
        return Plan(self.prior,(*self.layers,L))

    def spec(self):
        return dict(prior=self.prior.spec(),layers=[o.spec() for o in self.layers])


def reserving(m):
    return m["offer"]["mode"]!="keep" if m["stage"]=="entry" else m["action"]!=m["prior"]


def incumbent_move(row):
    p=row["prior"]
    return (any(p[k] for k in ("pulses","timed","edits","changes"))
            or any(reserving(m) for m in row["moves"]))


class Drive:
    def __init__(self,ps,plan,proposed):
        self.old=Earlier(ps,plan.prior,proposed)
        self.layers=plan.layers
        self.proposed=proposed
        self.seen=[0]*len(self.layers)
        self.pending={}
        self.route=[]

    def act(self,t,x,base,trace):
        a=self.old.act(t,x,base,trace)
        p=self.old.route[-1]
        busy=incumbent_move(p)
        moves=[]
        for i,L in enumerate(self.layers):
            if i in self.pending:
                when,frame,q=self.pending.pop(i)
                assert when+1==t and trace[-1].at.action==q.action
                observed=response(trace[-1])
                ok=bool(x[-1]) and not busy
                b,scores=None,None
                if ok:
                    if L.mode in ("force","matched"):
                        b=q.commit
                    else:
                        b,scores=L.route.read(frame,q,observed)
                actual=a if b is None else b
                moves.append(dict(layer=i,stage="answer",t=t,kind=q.mode,reply=observed,open=ok,
                                  prior=a,action=actual,advice=b,precommit=q.commit,scores=scores))
                busy|=actual!=a
                a=actual
                continue
            if (busy or not x[-1] or t>=H-1 or self.seen[i]>C["entry_slot"]):
                continue
            b=proposal(self.proposed,x,p["prior"]["intents"],a)
            if b is None or b==a:
                continue
            k=self.seen[i]
            self.seen[i]+=1
            if k!=C["entry_slot"]:
                continue
            frame=(*x,a,b)
            meta=None
            if L.mode=="observe":
                q=KEEP
            elif L.mode=="force":
                q=L.force
            else:
                q,meta=L.route.pick(frame,L.mode)
            moves.append(dict(layer=i,stage="entry",t=t,frame=frame,offer=asdict(q),route=meta))
            if q.mode!="keep":
                assert q.action in ACTIONS and ((q.action==a)==(q.mode=="watch"))
                if q.mode in ("watch","ask"):
                    self.pending[i]=(t,frame,q)
                a=q.action
                # A younger editor cannot replace an older layer's intended observation action.
                busy=True
        self.route.append(dict(prior=p,moves=moves))
        return a


class Episode(Session):
    def __init__(self,spec,ps,plan,proposed):
        super().__init__(spec,Identity(),None)
        self.drive=Drive(ps,plan,proposed)

    def inspect(self):
        s=super().inspect()
        if s is not None:
            at,j=s
            return replace(at,action=self.drive.act(at.t,at.x,at.base,self.trace)),j
        return None


def execute(arena,events,r,ps,plan,proposed,role):
    e=Episode(arena.specs[r],ps,plan,proposed)
    outcome=asdict(e.finish())
    z=dict(kind="run",case=r,role=role,route=e.drive.route,
           fork=e.drive.old.old.base.base.base.core.fork,**outcome)
    events.append(z)
    return z


def hit(row,depth,stage):
    return next((s for r in row["route"] for s in r["moves"]
                 if s["layer"]==depth and s["stage"]==stage),None)


def same_entry(ordinary,trial,depth):
    h,k=(hit(z,depth,"entry") for z in (ordinary,trial))
    assert h is not None and k is not None and (h["frame"],h["t"])==(k["frame"],k["t"])
    shared_prefix(ordinary,trial,h["t"])
    return h,k


def direct(ordinary,trial,depth):
    h,k=same_entry(ordinary,trial,depth)
    t=h["t"]
    assert trial["trace"][t]["at"]["action"]==k["offer"]["action"] and k["offer"]["mode"]=="act"
    return Direct(ordinary["case"],tuple(h["frame"]),k["offer"]["action"],ordinary["result"],trial["result"])


def question(run,arena,e,ps,plan,p,a,q,mode):
    """Record the ordinary branch once; rehearse only distinct, physically available alternatives."""
    d,r=len(plan.layers),a["case"]
    x=hit(a,d,"entry")
    t=x["t"]
    assert a["trace"][t]["at"]["action"]==x["frame"][-2]
    def enact(b,tail):
        f=Offer(mode,q,b)
        return run(arena,e,r,ps,plan.add(Layer("force",force=f)),p,"dev_"+mode+tail)
    if mode=="watch":
        alone=a
        assert q==x["frame"][-2]
        r0=a["route"][t+1] if t+1<len(a["trace"]) else None
        if r0 is None:
            available=False
        else:
            available=(not incumbent_move(r0["prior"])
                       and not any(reserving(m) for m in r0["moves"])
                       and bool(a["trace"][t+1]["at"]["x"][-1]))
        runs,steps=0,0
    else:
        assert q!=x["frame"][-2]
        alone=enact(None,"_first")
        h,k=same_entry(a,alone,d)
        assert alone["trace"][t]["at"]["action"]==q==k["offer"]["action"]
        ans=hit(alone,d,"answer")
        available=ans is not None and ans["open"]
        runs,steps=1,len(alone["trace"])
    y=None
    o=None
    if available:
        o=response(alone["trace"][t])
        b0=alone["trace"][t+1]["at"]["action"]
        out=[]
        for b in ACTIONS:
            if b==b0:
                z=alone
            else:
                z=enact(b,"_"+str(b))
                h,k=same_entry(a,z,d)
                shared_prefix(alone,z,t+1)
                f=hit(z,d,"answer")
                assert f["open"] and tuple(f["reply"])==o and f["t"]==t+1
                assert z["trace"][t+1]["at"]["action"]==b
                runs+=1
                steps+=len(z["trace"])
            out.append(z["result"])
        y=tuple(out)
    fact=Answer(a["case"],tuple(x["frame"]),q,o,a["result"],alone["result"],y)
    e.append(dict(kind="receipt",mode=mode,fact=asdict(fact),new_steps=steps,new_episodes=runs))
    return fact


def practice_row(ordinary,branches,d):
    x=hit(ordinary,d,"entry")
    if x is None:
        assert all(y["trace"]==ordinary["trace"] and y["result"]==ordinary["result"] for y in branches)
        return None
    offers=[]
    for y in branches:
        a,b=same_entry(ordinary,y,d)
        offers.append(Offer(**b["offer"]))
    rows=(ordinary,*branches)
    return Practice(ordinary["case"],tuple(x["frame"]),tuple(offers),
                    tuple(z["result"] for z in rows),tuple(len(z["trace"]) for z in rows))


def banks(arena,w,c):
    return tuple(roots(arena,o+1000*w,c["zones"],c[k]) for o,k in (
                 (6320000,"ordinary_each"),(6420000,"development_each"),(6520000,"practice_each"),
                 (6620000,"panel_each"),(6720000,"held_each")))


def study(arena,ps,anchor,token,proposed,c,seed,run=execute):
    installed,initial=anchor,token
    mem=Experience()
    events=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,dev,practice,panel,held=banks(arena,w,c)
        events.append(dict(kind="cycle",wave=w,world=world,token=token,ordinary=ordinary,
                           dev=dev,practice=practice,panel=panel,held=held))
        d=len(installed.layers)
        observe=installed.add(Layer("observe"))
        for r in ordinary:
            run(arena,events,r,ps,installed,proposed,"ordinary")
        pool=[]
        for r in dev:
            a=run(arena,events,r,ps,observe,proposed,"dev_current")
            at=hit(a,d,"entry")
            if at is None:
                continue
            alt=installed.add(Layer("force",force=Offer("act",at["frame"][-1])))
            b=run(arena,events,r,ps,alt,proposed,"dev_old")
            mem.paid.add_direct(direct(a,b,d))
            if a["result"]!=3 or b["result"]!=3:
                pool.append(a)
        rng=Random(seed+100*w)
        rng.shuffle(pool)
        events.append(dict(kind="enrolled",eligible=len(pool),actual=[p["case"] for p in pool[:c["questions"]]]))
        for a in pool[:c["questions"]]:
            x=tuple(hit(a,d,"entry")["frame"])
            order=rng.sample(ACTIONS,len(ACTIONS))
            offer=mem.paid.view.question(x,order,True)
            events.append(dict(kind="planned_question",case=a["case"],probe=offer.action,plan=asdict(offer)))
            mem.hear(question(run,arena,events,ps,installed,proposed,a,x[-2],"watch"))
            mem.hear(question(run,arena,events,ps,installed,proposed,a,offer.action,"ask"))
        # These candidate continuations do not change once the actual practice outcomes are known.
        candidate=mem.freeze()
        only=Route(candidate)
        proposals={m:installed.add(Layer(m,only)) for m in DRAFTS}
        events.append(dict(kind="frozen_continuations",spec=only.spec()))
        actual=[]
        for r in practice:
            a=run(arena,events,r,ps,observe,proposed,"practice_current")
            rows=tuple(run(arena,events,r,ps,proposals[m],proposed,"practice_"+m) for m in DRAFTS)
            if (f:=practice_row(a,rows,d)) is not None:
                actual.append(f)
                events.append(dict(kind="delivered",fact=asdict(f)))
        router=Route(candidate,actual)
        plans={"current":installed,**{m:installed.add(Layer(m,router)) for m in MODES}}
        tags={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",tokens=tags,plans={m:v.spec() for m,v in plans.items()}))
        outcomes,cost=batch(run,arena,events,ps,plans,proposed,panel,"panel_")
        decision=select(outcomes,cost,("without_natural","natural_only","measured","projected","matched","current"))
        m=decision["role"]
        installed,token=plans[m],tags[m]
        if m!="current":
            mem=Experience()
        events.append(dict(kind="adopt",decision=decision,chosen=token))
        batch(run,arena,events,ps,dict(plans,installed=installed),proposed,held,"held_")
    counts=Counter()
    for e in events:
        if e["kind"]=="run":
            counts.update({e["role"]:1,"episodes":1,"steps":len(e["trace"])})
    return dict(events=events,worlds=arena.archive(),counts=counts,initial=initial,final=token)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in old_jobs()]


def life(j):
    i,s,*a=j
    ps,anchor,token,proposed,parent=recover(i,*a)
    row=study(ChangingArena(s),ps,anchor,token,proposed,C,s)
    row.update(seed=s,index=i,source_seed=parent)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(row,f,separators=(",",":"),allow_nan=False)
    return row["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    pins,totals,rc={},Counter(),1
    try:
        for q in ("run1/exit.json","review1/exit.json"):
            assert json.loads((V320/q).read_bytes())["code"]==0
        src=json.loads((V320/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(src["seeds"])
        pins={k:digest(REPO/k) for k in src["inputs"]}
        assert pins==src["inputs"]
        paths=[*(V320/q for q in ("run1/start.json","run1/exit.json","review1/exit.json")),
               *(V320/"run1/data"/f"{C320['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/q for q in ("run_321.py","test_321.py","MODEL.md","contract.json")),
               REPO/"src/rfl_natural_feedback_v321/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(j[:2]) for j in work]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                totals.update(n)
                print(j[1],n["episodes"],n["steps"],flush=True)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        rc=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=rc,totals=totals,pins=len(pins),elapsed=time.perf_counter()-t,
                                   neural_parameter_updates=0))


if __name__=="__main__":
    main()

