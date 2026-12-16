"""A learner hears the real previous response, then tests and learns same-prefix choices."""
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
V321=HERE.parent/"natural_feedback_v321"
sys.path.insert(0,str(V321))
from run_321 import (C as C321,Drive as Earlier,Layer as EarlierLayer,Experience,Route,Practice,
                     Session,Identity,ChangingArena,H,digest,read,rr,write,normalize,roots,
                     recovery_of_answer,recover as recover_320,jobs as old_jobs,batch,
                     select,hit as last_hit,direct as old_direct,incumbent_move,reserving,shared_prefix)
from rfl_live_probe_v320 import Offer,response
from rfl_post_feedback_pairs_v322 import ACTIONS,MODES,Site,Visit,Fact,Memory

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
ARMS=("active","coverage")


def busy321(row):
    return incumbent_move(row["prior"]) or any(map(reserving,row["moves"]))


def from_tape(r,t,a,tape):
    s=tape[t-1]
    return Site(r,t,(*s["at"]["x"],s["at"]["action"],*response(s)),tuple(tape[t]["at"]["x"]),a)


def from_last(row):
    return tuple(Visit(from_tape(row["case"],t,s["at"]["action"],row["trace"]),row["result"])
                 for t,s in enumerate(row["trace"]) if t and s["at"]["x"][-1] and not busy321(row["route"][t]))


def practice(e):
    return Practice(e["root"],tuple(e["frame"]),tuple(Offer(**v) for v in e["choices"]),
                    tuple(e["results"]),tuple(e["cost"]))


def recover(i,*args):
    ps,plan,tag,proposed,parent=recover_320(i,*args)
    z=read(V321/"run1/data"/f"{C321['seed_start']+i}.json.gz")
    assert (z["initial"],z["source_seed"])==(tag,parent)
    mem=Experience()
    warm_visits,warm_facts=[],[]
    for e in z["events"]:
        k,role=e["kind"],e.get("role")
        if k=="cycle":
            assert tag==e["token"]
            same=tag==z["final"]
            depth=len(plan.layers)
            dev,learned,trials={},{},[]
            # A fresh list is kept for the just-frozen V321 continuations.
        elif role=="dev_current":
            dev[e["case"]]=e
            if same:
                warm_visits.extend(from_last(e))
        elif role=="dev_old":
            h=last_hit(e,depth,"entry")
            mem.paid.add_direct(old_direct(dev[e["case"]],e,depth))
            assert h["offer"]["mode"]=="act"
        elif role and role.startswith("dev_watch_"):
            learned[e["case"],int(role[-1])]=e
        elif role in ("ordinary","practice_current") and same:
            warm_visits.extend(from_last(e))
        elif k=="receipt":
            f=recovery_of_answer(e["fact"])
            mem.hear(f)
            if same and e["mode"]=="watch" and f.after is not None:
                a=dev[f.root]
                t=f.frame[0]+1
                assert not busy321(a["route"][t])
                site=from_tape(f.root,t,a["trace"][t]["at"]["action"],a["trace"])
                assert f.reply==tuple(site.past[-4:]) and a["result"]==f.reference
                for b,y in enumerate(f.after):
                    if b==site.action:
                        assert y==a["result"]
                    else:
                        c=learned[f.root,b]
                        shared_prefix(a,c,t)
                        assert c["result"]==y and c["trace"][t]["at"]["action"]==b
                        warm_facts.append(Fact(site,b,a["result"],y,(len(a["trace"]),len(c["trace"]))))
        elif k=="frozen_continuations":
            reader=mem.freeze()
            assert Route(reader).spec()==e["spec"]
        elif k=="delivered":
            trials.append(practice(e["fact"]))
        elif k=="drafts":
            drafts=e["plans"]
            router=Route(reader,trials)
            assert drafts["current"]==plan.spec()
        elif k=="adopt":
            m=e["decision"]["role"]
            if m!="current":
                plan=plan.add(EarlierLayer(m,router))
                assert plan.spec()==drafts[m]
                mem=Experience()
            tag=e["chosen"]
    assert tag==z["final"]
    actual=next(r for r in reversed(z["events"]) if r.get("role")=="held_installed")
    restored=Earlier(ps,plan,proposed)
    tape=rr(actual).trace
    assert all(restored.act(t,o.at.x,o.at.base,tape[:t])==o.at.action for t,o in enumerate(tape))
    assert normalize(restored.route)==actual["route"]
    return ps,Plan(plan),tag,proposed,tuple(warm_visits),tuple(warm_facts),z["seed"]


@dataclass(frozen=True)
class Layer:
    mode: str
    reader: object = None
    tick: int = -1
    trial: int = -1
    ordinal: int = -1

    def spec(self):
        return dict(mode=self.mode,nominal=len(self.reader.visits) if self.reader is not None else 0,
                    pairs=len(self.reader.facts) if self.reader is not None else 0,
                    tick=self.tick,trial=self.trial,ordinal=self.ordinal)


@dataclass(frozen=True)
class Plan:
    prior: object
    layers: tuple=()

    def add(self,L):
        return Plan(self.prior,(*self.layers,L))

    def spec(self):
        return dict(prior=self.prior.spec(),layers=[p.spec() for p in self.layers])


class Drive:
    def __init__(self,root,ps,plan,proposed):
        self.root=root
        self.old=Earlier(ps,plan.prior,proposed)
        self.layers=plan.layers
        self.used=[False]*len(self.layers)
        self.visited=[0]*len(self.layers)
        self.route=[]

    def act(self,t,x,base,trace):
        a=self.old.act(t,x,base,trace)
        last=self.old.route[-1]
        visits=[]
        if t and x[-1] and not busy321(last):
            o=trace[-1]
            for i,L in enumerate(self.layers):
                if self.used[i]:
                    continue
                z=Site(self.root,t,(*o.at.x,o.at.action,*response(o)),tuple(x),a)
                j=self.visited[i]
                self.visited[i]+=1
                if L.mode=="observe":
                    b=a
                elif L.mode=="force":
                    b=L.trial if t==L.tick else a
                elif L.mode=="prospective":
                    if j==L.ordinal:
                        order=tuple((k+self.root)%4 for k in ACTIONS)
                        _,b,_,_=L.reader.question((z,),order,False)
                    else:
                        b=a
                else:
                    b,_=L.reader.choose(z,"paired" if L.mode=="coverage" else L.mode)
                visits.append((i,a,b))
                if b!=a:
                    self.used[i]=True
                    a=b
                    break
        self.route.append(dict(prior=last,visits=visits))
        return a


class Episode(Session):
    def __init__(self,world,root,ps,plan,p):
        super().__init__(world,Identity(),None)
        self.drive=Drive(root,ps,plan,p)

    def inspect(self):
        z=super().inspect()
        if z is not None:
            v,j=z
            return replace(v,action=self.drive.act(v.t,v.x,v.base,self.trace)),j
        return None


def execute(arena,events,r,ps,plan,p,role):
    e=Episode(arena.specs[r],r,ps,plan,p)
    report=asdict(e.finish())
    z=dict(kind="run",role=role,case=r,route=e.drive.route,
           fork=e.drive.old.old.old.base.base.base.core.fork,**report)
    events.append(z)
    return z


def sites(row,d):
    return tuple(from_tape(row["case"],t,a,row["trace"]) for t,p in enumerate(row["route"])
                 for i,a,b in p["visits"] if i==d)


def move(row,d):
    return next(((t,a,b) for t,r in enumerate(row["route"]) for i,a,b in r["visits"] if i==d and a!=b),None)


def fact(a,b,s,q):
    shared_prefix(a,b,s.tick)
    x,y=a["trace"][s.tick]["at"],b["trace"][s.tick]["at"]
    assert (x["action"],y["action"])==(s.action,q) and x["x"]==y["x"]
    return Fact(s,q,a["result"],b["result"],(len(a["trace"]),len(b["trace"])))


def bank(arena,w,c):
    return tuple(roots(arena,o+1000*w,c["zones"],c[k]) for o,k in (
        (6820000,"ordinary_each"),(6920000,"diagnostic_each"),(7020000,"prospective_each"),
        (7120000,"panel_each"),(7220000,"held_each")))


def study(arena,ps,base,token,proposed,visits,facts,c,seed,run=execute):
    init,installed=token,base
    models={a:Memory(visits,facts) for a in ARMS}
    e=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,diagnose,rehearse,panel,held=bank(arena,w,c)
        d=len(installed.layers)
        observer=installed.add(Layer("observe"))
        e.append(dict(kind="cycle",wave=w,world=world,token=token,ordinary=ordinary,diagnose=diagnose,
                      rehearsal=rehearse,panel=panel,held=held,baseline_rows=len(models["active"].visits),
                      pair_rows={a:len(m.facts) for a,m in models.items()}))
        pool=[]
        def witnessed(row):
            ss=sites(row,d)
            for p in ss:
                for m in models.values():
                    m.learn(Visit(p,row["result"]))
            return ss
        for rs,role in ((ordinary,"ordinary"),(diagnose,"diagnose_current")):
            for r in rs:
                row=run(arena,e,r,ps,observer,proposed,role)
                ss=witnessed(row)
                if role=="diagnose_current" and row["result"]!=3 and ss:
                    pool.append((row,ss))
        rng=Random(seed+100*w)
        rng.shuffle(pool)
        e.append(dict(kind="pool",count=len(pool),chosen=[row["case"] for row,_ in pool[:c["buy"]]]))
        for a,ss in pool[:c["buy"]]:
            local={}
            order=tuple(rng.sample(ACTIONS,len(ACTIONS)))
            for m in ARMS:
                R=models[m].view
                s,b,f,g=R.question(ss,order,m=="active")
                k=s.tick,b
                e.append(dict(kind="query",arm=m,site=asdict(s),trial=b,paired=asdict(f),
                              marginal=asdict(g),physical=k not in local))
                if k not in local:
                    p=installed.add(Layer("force",tick=s.tick,trial=b))
                    out=run(arena,e,a["case"],ps,p,proposed,"failure_"+m)
                    assert move(out,d)==(s.tick,s.action,b)
                    local[k]=fact(a,out,s,b)
                y=local[k]
                models[m].hear(y)
                after=models[m].view.choose(s,"paired")[0]
                before=R.choose(s,"paired")[0]
                e.append(dict(kind="receipt",arm=m,source="after_failure",fact=asdict(y),pre=before,post=after,
                              paid=y.bill[1]))
        prior=models["coverage"].view
        rehearsal_obs=[]
        rehearsal_pairs=[]
        for j,r in enumerate(rehearse):
            # Fixed availability slot; the action itself is selected online without any outcome.
            p=installed.add(Layer("prospective",prior,ordinal=(seed+j+w)%4))
            a=run(arena,e,r,ps,observer,proposed,"practice_current")
            y=run(arena,e,r,ps,p,proposed,"practice_trial")
            rehearsal_obs.extend(Visit(q,a["result"]) for q in sites(a,d))
            diff=move(y,d)
            if diff:
                t,u,b=diff
                s=next(v for v in sites(a,d) if v.tick==t)
                f=fact(a,y,s,b)
                rehearsal_pairs.append(f)
                e.append(dict(kind="receipt",arm="shared",source="prospective",fact=asdict(f),paid=f.bill[1]))
            else:
                assert a["trace"]==y["trace"] and a["result"]==y["result"]
        for m in models.values():
            for v in rehearsal_obs:
                m.learn(v)
            for f in rehearsal_pairs:
                m.hear(f)
        plans={"current":installed,**{k:installed.add(Layer(k,models["coverage" if k=="coverage" else "active"].view))
                                        for k in MODES}}
        tokens={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        e.append(dict(kind="drafts",plans={m:g.spec() for m,g in plans.items()},tokens=tokens))
        values,cost=batch(run,arena,e,ps,plans,proposed,panel,"panel_")
        decision=select(values,cost,("coverage","stale","unadjusted","marginal","paired","current"))
        m=decision["role"]
        installed,token=plans[m],tokens[m]
        if m!="current":
            models={a:Memory() for a in ARMS}
        e.append(dict(kind="adopt",decision=decision,chosen=token))
        batch(run,arena,e,ps,dict(plans,installed=installed),proposed,held,"held_")
    counted=Counter()
    for p in e:
        if p["kind"]=="run":
            counted.update({p["role"]:1,"episodes":1,"steps":len(p["trace"])})
    return dict(events=e,worlds=arena.archive(),counts=counted,initial=init,final=token)


def jobs():
    return [(i,C["seed_start"]+i,*xs) for i,_,*xs in old_jobs()]


def life(job):
    i,s,*xs=job
    ps,plan,tag,proposed,visits,facts,parent=recover(i,*xs)
    z=study(ChangingArena(s),ps,plan,tag,proposed,visits,facts,C,s)
    z.update(seed=s,index=i,source_seed=parent)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as stream:
            json.dump(z,stream,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    pins,totals,status={},Counter(),1
    try:
        for p in ("run1/exit.json","review1/exit.json"):
            assert json.loads((V321/p).read_bytes())["code"]==0
        src=json.loads((V321/"run1/start.json").read_bytes())
        work=jobs()
        assert len(src["seeds"])==C["life_count"]==len(work)
        pins={k:digest(REPO/k) for k in src["inputs"]}
        assert pins==src["inputs"]
        paths=[*(V321/x for x in ("run1/start.json","run1/exit.json","review1/exit.json")),
               *(V321/"run1/data"/f"{C321['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/x for x in ("run_322.py","test_322.py","MODEL.md","contract.json")),
               REPO/"src/rfl_post_feedback_pairs_v322/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],contract=C,inputs=pins))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                totals.update(n)
                print(j[1],n["episodes"],n["steps"],flush=True)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        status=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=status,totals=totals,pins=len(pins),
                                   elapsed=time.perf_counter()-t,parameter_updates=0))


if __name__=="__main__":
    main()

