"""Buy actual tests of applicability in another live context, not just an answer at the probe site."""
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
V323=HERE.parent/"prospective_unknown_v323"
sys.path.insert(0,str(V323))
from run_323 import (C as C323,ARMS as OLD_ARMS,Layer as EarlierLayer,Drive as Earlier,
                     Session,Identity,ChangingArena,Model,Want,Site,Visit,Fact,ACTIONS,
                     recover as r322,answer,site,rr,read,digest,write,normalize,roots,
                     jobs as old_jobs,batch,select,busy as last_busy,visits as last_visits,
                     from_tape,shared_prefix)
from rfl_live_probe_v320 import response
from rfl_prospective_unknown_v323 import allocate as fill
from rfl_tested_transfer_v324 import ARMS,MODES,Book,initial_scopes,edge,allocate

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def recover(i,*args):
    ps,base,token,p,old,facts,parent=r322(i,*args)
    f=read(V323/"run1/data"/f"{C323['seed_start']+i}.json.gz")
    assert (f["initial"],f["source_seed"])==(token,parent)
    m=Model(old,facts)
    carry=Model(old,facts) if token==f["final"] else Model()
    for e in f["events"]:
        k,role=e["kind"],e.get("role")
        if k=="cycle":
            assert token==e["token"]
            same=token==f["final"]
            d=len(base.layers)
            ordinary=[]
        elif role in ("ordinary","diagnose_current"):
            v=last_visits(e,d)
            m.learn(v)
            if same:
                carry.learn(v)
        elif k=="failure_answer":
            y=answer(e["fact"])
            m.hear(y)
            if same:
                carry.hear(y)
        elif role=="scout":
            ordinary.extend(last_visits(e,d))
        elif k=="committed":
            m.learn(ordinary)
            if same:
                carry.learn(ordinary)
            books={a:Model(m.visits.values(),m.facts.values()) for a in OLD_ARMS}
        elif k=="answer":
            y=answer(e["fact"])
            books[e["arm"]].hear(y)
            if same:
                carry.hear(y)
        elif k=="drafts":
            plans=e["plans"]
            assert plans["current"]==base.spec()
        elif k=="adopt":
            role=e["decision"]["role"]
            if role!="current":
                b=m if role=="no_answer" else books["coverage" if role=="coverage" else "targeted"]
                base=base.add(EarlierLayer(role,b.view))
                assert base.spec()==plans[role]
                m=Model()
            else:
                m=books["targeted"]
            token=e["chosen"]
    assert token==f["final"]
    z=next(e for e in reversed(f["events"]) if e.get("role")=="held_installed")
    r=Earlier(z["case"],ps,base,p)
    t=rr(z).trace
    assert all(r.act(j,o.at.x,o.at.base,t[:j])==o.at.action for j,o in enumerate(t))
    assert normalize(r.route)==z["route"]
    return ps,Plan(base),token,p,tuple(carry.visits.values()),tuple(carry.facts.values()),f["seed"]


@dataclass(frozen=True)
class Layer:
    mode:str
    brain:object=None
    tick:int=-1
    trial:int=-1

    def spec(self):
        z=self.brain
        return dict(mode=self.mode,tick=self.tick,trial=self.trial,
                    nominal=len(z.visits) if z is not None else 0,
                    pairs=len(z.facts) if z is not None else 0,
                    conjectures=len(z.scopes) if z is not None and hasattr(z,"scopes") else 0)


@dataclass(frozen=True)
class Plan:
    prior:object
    layers:tuple=()
    def add(self,h):
        return Plan(self.prior,(*self.layers,h))
    def spec(self):
        return dict(prior=self.prior.spec(),layers=[a.spec() for a in self.layers])


def busy(p):
    return last_busy(p["prior"]) or any(a!=b for _,a,b in p["visits"])


class Drive:
    def __init__(self,root,ps,plan,p):
        self.root=root
        self.old=Earlier(root,ps,plan.prior,p)
        self.layers=plan.layers
        self.done=[False]*len(self.layers)
        self.recorded=[False]*len(self.layers)
        self.route=[]

    def act(self,t,x,base,history):
        a=self.old.act(t,x,base,history)
        r=self.old.route[-1]
        choices,nominations=[],[]
        if t and x[-1] and not busy(r):
            prev=history[-1]
            for i,L in enumerate(self.layers):
                if self.done[i]:
                    continue
                s=Site(self.root,t,(*prev.at.x,prev.at.action,*response(prev)),tuple(x),a)
                b=a
                if L.mode=="force" and L.tick==t:
                    b=L.trial
                elif L.mode in ("source","scout","witness") and not self.recorded[i]:
                    if (q:=L.brain.want(s)) is not None:
                        nominations.append((i,asdict(q)))
                        self.recorded[i]=True
                        if L.mode=="witness":
                            b=q.trial
                elif L.mode in MODES:
                    b=L.brain.choose(s,L.mode=="pooled")
                choices.append((i,a,b))
                if b!=a:
                    self.done[i]=True
                    a=b
                    break
        self.route.append(dict(prior=r,visits=choices,nominations=nominations))
        return a


class Episode(Session):
    def __init__(self,w,r,ps,p,x):
        super().__init__(w,Identity(),None)
        self.drive=Drive(r,ps,p,x)
    def inspect(self):
        z=super().inspect()
        if z is not None:
            o,j=z
            return replace(o,action=self.drive.act(o.t,o.x,o.base,self.trace)),j
        return None


def execute(arena,e,r,ps,plan,p,role):
    z=Episode(arena.specs[r],r,ps,plan,p)
    f=asdict(z.finish())
    d=dict(kind="run",case=r,role=role,route=z.drive.route,
           fork=z.drive.old.old.old.old.old.base.base.base.core.fork,**f)
    e.append(d)
    return d


def visits(z,depth):
    return tuple(Visit(from_tape(z["case"],t,a,z["trace"]),z["result"])
                 for t,r in enumerate(z["route"]) for i,a,b in r["visits"] if i==depth)


def proposal(z,depth):
    q=next((a for r in z["route"] for i,a in r["nominations"] if i==depth),None)
    return Want(site(q["site"]),q["trial"],q["reason"]) if q is not None else None


def move(z,depth):
    return next(((t,a,b) for t,r in enumerate(z["route"]) for i,a,b in r["visits"] if i==depth and a!=b),None)


def matched(a,b,w,depth):
    s=w.site
    assert move(b,depth)==(s.tick,s.action,w.trial)
    shared_prefix(a,b,s.tick)
    assert a["trace"][s.tick]["at"]["action"]==s.action
    assert b["trace"][s.tick]["at"]["action"]==w.trial
    assert not (a["result"]|b["result"]) & ~s.current[-1]
    return Fact(s,w.trial,a["result"],b["result"],(len(a["trace"]),len(b["trace"])))


def banks(arena,w,c):
    return tuple(roots(arena,q+1000*w,c["zones"],c[k]) for q,k in (
        (7820000,"ordinary_each"),(7920000,"diagnostic_each"),(8020000,"source_each"),
        (8120000,"scout_each"),(8220000,"panel_each"),(8320000,"held_each")))


def study(arena,ps,anchor,tag,p,inherited_v,inherited_f,c,seed,run=execute):
    installed,token=anchor,tag
    shared=Model(inherited_v,inherited_f)
    e=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,diagnostic,source,scouts,panel,held=banks(arena,w,c)
        d=len(installed.layers)
        observe=installed.add(Layer("observe"))
        e.append(dict(kind="cycle",wave=w,world=world,token=token,ordinary=ordinary,diagnostic=diagnostic,
                      source=source,scouts=scouts,panel=panel,held=held,nominal=len(shared.visits),
                      receipts=len(shared.facts)))
        def runfork(a,q,role):
            x=installed.add(Layer("force",tick=q.site.tick,trial=q.trial))
            return matched(a,run(arena,e,a["case"],ps,x,p,role),q,d)

        failed=[]
        for rr_,role in ((ordinary,"ordinary"),(diagnostic,"diagnose_current")):
            for r in rr_:
                z=run(arena,e,r,ps,observe,p,role)
                v=visits(z,d)
                shared.learn(v)
                if role=="diagnose_current" and v and z["result"]!=3:
                    failed.append((z,tuple(a.site for a in v)))
        choices=Random(seed+100*w)
        choices.shuffle(failed)
        for z,v in failed[:c["failures"]]:
            q=shared.view.at_failure(v,choices.sample(ACTIONS,len(ACTIONS)))
            a=runfork(z,q.want,"source_failure")
            shared.hear(a)
            e.append(dict(kind="source_answer",source="after_failure",want=asdict(q.want),fact=asdict(a)))
        # Small, shared coverage of what the policy would normally consider before any terminal is supplied.
        rec={}
        possible=[]
        before=shared.view
        plan=installed.add(Layer("source",before))
        for r in source:
            z=run(arena,e,r,ps,plan,p,"source_scout")
            rec[r]=z
            if (a:=proposal(z,d)) is not None:
                possible.append(a)
        seeds=fill(before,tuple(possible),c["source_buys"])["coverage"]
        e.append(dict(kind="source_committed",queries=[asdict(q.want) for q in seeds]))
        for z in rec.values():
            shared.learn(visits(z,d))
        for q in seeds:
            a=runfork(rec[q.want.site.root],q.want,"source_calibrate")
            shared.hear(a)
            e.append(dict(kind="source_answer",source="scheduled",want=asdict(q.want),fact=asdict(a)))
        v,f=tuple(shared.visits.values()),tuple(shared.facts.values())
        scopes=initial_scopes(f)
        prior=Book(v,f,scopes).view
        e.append(dict(kind="conjectures",scopes=[[list(k),asdict(h)] for k,h in scopes.items()]))
        phase_scout=installed.add(Layer("scout",prior))
        witness=installed.add(Layer("witness",prior))
        menu=[]
        actual={}
        for r in scouts:
            z=run(arena,e,r,ps,phase_scout,p,"scout")
            actual[r]=z
            if (q:=proposal(z,d)) is not None:
                menu.append(q)
        orders=allocate(prior,tuple(menu),c["buy"])
        e.append(dict(kind="committed",offered=[asdict(q) for q in menu],
                      lists={a:[asdict(q) for q in b] for a,b in orders.items()}))
        for z in actual.values():
            shared.learn(visits(z,d))
        model={a:Book(shared.visits.values(),shared.facts.values(),scopes) for a in ARMS}
        paid={}
        for arm,qs in orders.items():
            for q in qs:
                me=model[arm]
                s,b=q.want.site,q.want.trial
                k=edge(s,b)
                other=tuple(z for z in menu if z.site.root!=s.root and edge(z.site,z.trial)==k)
                before=me.view
                p0=before.choose(s)
                fresh=s.root not in paid
                if fresh:
                    paid[s.root]=runfork(actual[s.root],q.want,"acquire_"+arm)
                z=paid[s.root]
                assert z.site==s and z.trial==b
                start,end,logratio=me.hear(z)
                after=me.view
                which=[[m.site.root,before.choose(m.site),after.choose(m.site)] for m in other
                       if before.choose(m.site)!=after.choose(m.site)]
                e.append(dict(kind="answer",arm=arm,fact=asdict(z),physical=fresh,old=p0,new=after.choose(s),
                              other=which,w0=start,w1=end,loglr=logratio,paid=z.bill[1]))
        plans={"current":installed,**{a:installed.add(Layer(a,model[a].view)) for a in
                                     ("coverage","local","transfer")},
               "pooled":installed.add(Layer("pooled",model["transfer"].view))}
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        e.append(dict(kind="drafts",tokens=names,plans={k:v.spec() for k,v in plans.items()}))
        result,cost=batch(run,arena,e,ps,plans,p,panel,"panel_")
        decision=select(result,cost,("coverage","local","pooled","transfer","current"))
        role=decision["role"]
        installed,token=plans[role],names[role]
        shared=Model(model["transfer"].visits,model["transfer"].facts.values()) if role=="current" else Model()
        e.append(dict(kind="adopt",decision=decision,chosen=token))
        batch(run,arena,e,ps,dict(plans,installed=installed,witness=witness),p,held,"held_")
    quantities=Counter()
    for v in e:
        if v["kind"]=="run":
            quantities.update({v["role"]:1,"episodes":1,"steps":len(v["trace"])})
    return dict(initial=tag,final=token,counts=quantities,events=e,worlds=arena.archive())


def jobs():
    return [(i,C["seed_start"]+i,*q) for i,_,*q in old_jobs()]


def life(j):
    i,s,*a=j
    ps,base,tag,p,v,f,prior=recover(i,*a)
    z=study(ChangingArena(s),ps,base,tag,p,v,f,C,s)
    z.update(seed=s,index=i,source_seed=prior)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as stream:
            json.dump(z,stream,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    total,pins,code=Counter(),{},1
    try:
        for k in ("run1/exit.json","review1/exit.json","direction1/exit.json"):
            assert json.loads((V323/k).read_bytes())["code"]==0
        prev=json.loads((V323/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(prev["seeds"])
        pins={k:digest(REPO/k) for k in prev["inputs"]}
        assert pins==prev["inputs"]
        add=[*(V323/k for k in ("run1/start.json","run1/exit.json","review1/exit.json")),
             *(V323/"run1/data"/f"{C323['seed_start']+i}.json.gz" for i,*_ in work),
             *(HERE/k for k in ("run_324.py","contract.json","MODEL.md","test_324.py")),
             REPO/"src/rfl_tested_transfer_v324/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in add)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],contract=C,inputs=pins))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                total.update(n)
                print(j[1],n["episodes"],n["steps"],flush=True)
        assert total["episodes"]<=C["max_episodes"] and total["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=total,pins=len(pins),elapsed=time.perf_counter()-t,
                                   parameter_updates=0))


if __name__=="__main__":
    main()

