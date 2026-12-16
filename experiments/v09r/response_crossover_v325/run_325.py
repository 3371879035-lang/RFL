"""Actual first-action by continuation crossover, learned live follow-up, and whole-policy trials."""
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
V324=HERE.parent/"tested_transfer_v324"
sys.path.insert(0,str(V324))
from run_324 import (C as C324,Layer as EarlierLayer,Drive as Earlier,Model,Site,Visit,Fact,Want,
                     Session,Identity,ChangingArena,read,rr,normalize,write,digest,roots,
                     shared_prefix,ACTIONS,answer,busy as earlier_busy,visits as earlier_visits,
                     recover as r323,jobs as old_jobs,batch,select)
from rfl_tested_transfer_v324 import Book,Scope,ARMS as OLD_ARMS
from rfl_prospective_unknown_v323 import allocate
from rfl_live_probe_v320 import response
from rfl_response_crossover_v325 import (Next,Tail,Follow,Rehearsal,Entry,Learned,
                                       MODES,KEEP,DIRECT,OBSERVE,CHANGE_FOLLOW)

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def recover(i,*args):
    ps,base,tag,p,v,f,parent=r323(i,*args)
    raw=read(V324/"run1/data"/f"{C324['seed_start']+i}.json.gz")
    assert (raw["initial"],raw["source_seed"])==(tag,parent)
    m=Model(v,f)
    carry=Model(v,f) if tag==raw["final"] else Model()
    for q in raw["events"]:
        k,role=q["kind"],q.get("role")
        if k=="cycle":
            assert q["token"]==tag
            same=tag==raw["final"]
            d=len(base.layers)
            ordinary=[]
        elif role in ("ordinary","diagnose_current","source_scout"):
            z=earlier_visits(q,d)
            m.learn(z)
            if same:
                carry.learn(z)
        elif role=="scout":
            ordinary.extend(earlier_visits(q,d))
        elif k=="source_answer":
            z=answer(q["fact"])
            m.hear(z)
            if same:
                carry.hear(z)
        elif k=="conjectures":
            scope={tuple(v):Scope(**s) for v,s in q["scopes"]}
        elif k=="committed":
            m.learn(ordinary)
            if same:
                carry.learn(ordinary)
            old={a:Book(m.visits.values(),m.facts.values(),scope) for a in OLD_ARMS}
        elif k=="answer":
            z=answer(q["fact"])
            l,r,v1=old[q["arm"]].hear(z)
            assert (l,r,v1)==(q["w0"],q["w1"],q["loglr"])
            if same:
                carry.hear(z)
        elif k=="drafts":
            plans=q["plans"]
            assert base.spec()==plans["current"]
        elif k=="adopt":
            a=q["decision"]["role"]
            if a=="current":
                m=Model(old["transfer"].visits,old["transfer"].facts.values())
            else:
                z=old["transfer" if a=="pooled" else a]
                base=base.add(EarlierLayer(a,z.view))
                assert base.spec()==plans[a]
                m=Model()
            tag=q["chosen"]
    assert tag==raw["final"]
    q=next(r for r in reversed(raw["events"]) if r.get("role")=="held_installed")
    d=Earlier(q["case"],ps,base,p)
    t=rr(q).trace
    assert all(d.act(j,x.at.x,x.at.base,t[:j])==x.at.action for j,x in enumerate(t))
    assert normalize(d.route)==q["route"]
    return ps,Plan(base),tag,p,tuple(carry.visits.values()),tuple(carry.facts.values()),raw["seed"]


@dataclass(frozen=True)
class Layer:
    mode:str
    learned:object=None
    first_tick:int=-1
    first_action:int=-1
    next_action:int=-1
    rehearsal:int=-1

    def spec(self):
        return dict(mode=self.mode,learned=self.learned.spec() if self.learned is not None else None,
                    first_tick=self.first_tick,first_action=self.first_action,
                    next_action=self.next_action,rehearsal=self.rehearsal)


@dataclass(frozen=True)
class Plan:
    prior:object
    layers:tuple=()
    def add(self,t):
        return Plan(self.prior,(*self.layers,t))
    def spec(self):
        return dict(prior=self.prior.spec(),layers=[t.spec() for t in self.layers])


def previous_reserved(r):
    return earlier_busy(r["prior"]) or any(a!=b for _,a,b in r["visits"])


class Drive:
    def __init__(self,root,ps,plan,p):
        self.root=root
        self.old=Earlier(root,ps,plan.prior,p)
        self.layers=plan.layers
        self.used=[False]*len(self.layers)
        self.nominated=[False]*len(self.layers)
        self.pending={}
        self.route=[]

    def act(self,t,x,base,trace):
        a=self.old.act(t,x,base,trace)
        old=self.old.route[-1]
        free=bool(t and x[-1] and not previous_reserved(old))
        occupied=not free
        decisions,seen=[],[]
        for i,L in enumerate(self.layers):
            if (q:=self.pending.pop(i,None)) is not None:
                s,c,pre=q
                assert s.tick+1==t and trace[-1].at.action==c
                n=Next(s,c,response(trace[-1]),tuple(x),a)
                v=None
                if not occupied:
                    if L.mode in ("fixed","blind"):
                        v=pre
                    elif L.mode!="first_only":
                        v,_=L.learned.tail.read(n,"immediate" if L.mode=="immediate" else "live")
                b=a if v is None else v
                decisions.append(dict(layer=i,phase="tail",at=t,opened=not occupied,first=c,
                                      feedback=n.feedback,current=n.current,commit=pre,prior=a,action=b,reserved=b!=a))
                occupied|=(b!=a)
                a=b
                continue
            if self.used[i] or occupied:
                continue
            seen.append((i,a))
            if t>=13:
                continue
            f=trace[-1]
            s=Site(self.root,t,(*f.at.x,f.at.action,*response(f)),tuple(x),a)
            if L.mode=="observe":
                continue
            if L.mode=="fixed":
                if L.first_tick!=t:
                    continue
                b=L.first_action
                more=L.next_action!=-1
                m=OBSERVE if more and b==a else CHANGE_FOLLOW if more else DIRECT
                proposed=b
            else:
                proposed=L.learned.propose(s)
                if L.mode=="scout":
                    if self.nominated[i]:
                        continue
                    decisions.append(dict(layer=i,phase="proposal",at=t,site=asdict(s),trail=proposed,reserved=False))
                    self.nominated[i]=True
                    continue
                if L.mode=="practice":
                    m=L.rehearsal
                else:
                    m,_=L.learned.entry.pick(s,proposed,L.mode)
                b=proposed if m in (DIRECT,CHANGE_FOLLOW) else a
                more=m in (OBSERVE,CHANGE_FOLLOW)
            pre=None
            if more:
                if L.mode=="fixed":
                    pre=L.next_action
                elif L.mode=="blind":
                    pre,_=L.learned.tail.read(Next(s,b,(),(),-1),"blind")
                self.pending[i]=(s,b,pre)
            occupied=m!=KEEP
            decisions.append(dict(layer=i,phase="entry",at=t,site=asdict(s),proposal=proposed,
                                  program=m,prior=a,action=b,reserved=occupied))
            a=b
            self.used[i]=True
        self.route.append(dict(prior=old,free=free,seen=seen,decisions=decisions))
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
    truth=asdict(z.finish())
    s=dict(kind="run",case=r,role=role,route=z.drive.route,
           fork=z.drive.old.old.old.old.old.old.base.base.base.core.fork,**truth)
    e.append(s)
    return s


def decision(z,d,kind):
    return next((a for r in z["route"] for a in r["decisions"] if a["layer"]==d and a["phase"]==kind),None)


def bits(a):
    return Site(a["root"],a["tick"],tuple(a["past"]),tuple(a["current"]),a["action"])


def visited(z,d):
    v=z["trace"]
    return tuple(Visit(Site(z["case"],i,(*v[i-1]["at"]["x"],v[i-1]["at"]["action"],*response(v[i-1])),
                            tuple(v[i]["at"]["x"]),a),z["result"])
                 for i,t in enumerate(z["route"]) for j,a in t["seen"] if j==d and i<13)


def want(z,d):
    q=decision(z,d,"proposal")
    return Want(bits(q["site"]),q["trail"],"scheduled") if q is not None else None


def tailstate(z,d,s):
    t=s.tick+1
    if t>=len(z["trace"]) or not z["route"][t]["free"]:
        return None
    if any(n["layer"]<d and n["reserved"] for n in z["route"][t]["decisions"]):
        return None
    v=z["trace"]
    return Next(s,v[t-1]["at"]["action"],response(v[t-1]),tuple(v[t]["at"]["x"]),v[t]["at"]["action"])


def cross(a,b,x,y,s,r):
    t=s.tick+1
    shared_prefix(a,x,t)
    shared_prefix(b,y,t)
    assert x["trace"][t]["at"]["action"]==y["trace"][t]["at"]["action"]==r
    return tuple(q["result"] for q in (a,b,x,y))


def banks(arena,w,c):
    return tuple(roots(arena,o+1000*w,c["zones"],c[k]) for o,k in (
        (8420000,"ordinary_each"),(8520000,"diagnostic_each"),(8620000,"practice_each"),
        (8720000,"panel_each"),(8820000,"held_each")))


def study(arena,ps,anchor,tag,p,v,f,c,seed,run=execute):
    installed,token=anchor,tag
    shared=Model(v,f)
    crossed={}
    events=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,diagnose,practice,panel,held=banks(arena,w,c)
        depth=len(installed.layers)
        observer=installed.add(Layer("observe"))
        events.append(dict(kind="cycle",wave=w,world=world,token=token,ordinary=ordinary,diagnose=diagnose,
                           practice=practice,panel=panel,held=held))
        pool={}
        candidates=[]
        for r in ordinary:
            z=run(arena,events,r,ps,observer,p,"ordinary")
            shared.learn(visited(z,depth))
        # Freeze the proposal-generating policy for the whole prospective batch.
        choose=Model(shared.visits.values(),shared.facts.values()).view
        scout=installed.add(Layer("scout",Learned(choose,Tail(),Entry())))
        for r in diagnose:
            z=run(arena,events,r,ps,scout,p,"diagnose_current")
            pool[r]=z
            if (a:=want(z,depth)) is not None:
                candidates.append(a)
        planned=allocate(choose,tuple(candidates),c["planned"])["coverage"]
        events.append(dict(kind="scheduled",questions=[asdict(x.want) for x in planned]))
        reserved={x.want.site.root for x in planned}
        for z in pool.values():
            shared.learn(visited(z,depth))
        rng=Random(seed+100*w)
        failures=[r for r,z in pool.items() if r not in reserved and z["result"]!=3 and visited(z,depth)]
        rng.shuffle(failures)

        def fork(s,b,r,role):
            return run(arena,events,s.root,ps,installed.add(Layer("fixed",first_tick=s.tick,
                                       first_action=b,next_action=r)),p,role)

        def family(q,label):
            s,b=q.site,q.trial
            a=pool[s.root]
            z=fork(s,b,-1,"first_trial")
            shared_prefix(a,z,s.tick)
            assert (a["trace"][s.tick]["at"]["action"],z["trace"][s.tick]["at"]["action"])==(s.action,b)
            f0=Fact(s,b,a["result"],z["result"],(len(a["trace"]),len(z["trace"])))
            shared.hear(f0)
            u,v=(tailstate(r,depth,s) for r in (a,z))
            R=None
            if u is not None and v is not None:
                r,weight=Tail(crossed.values()).clamp(u,v,rng.sample(ACTIONS,len(ACTIONS)))
                events.append(dict(kind="tail_question",root=s.root,a=asdict(u),b=asdict(v),
                                   action=r,criterion=weight))
                x=fork(s,s.action,r,"hold_original")
                y=fork(s,b,r,"hold_altered")
                results=cross(a,z,x,y,s,r)
                R=dict(second=r,results=results)
                for j,(n,p0,p1) in enumerate(((u,a,x),(v,z,y))):
                    v0=Follow(n,r,p0["result"],p1["result"],(len(p0["trace"]),len(p1["trace"])))
                    crossed[s.root,j]=v0
                    events.append(dict(kind="tail_fact",record=asdict(v0)))
            events.append(dict(kind="first_fact",source=label,fact=asdict(f0),crossed=R))

        for q in planned:
            family(q.want,"scheduled")
        for root in failures[:c["failed"]]:
            ss=tuple(v.site for v in visited(pool[root],depth))
            q=shared.view.at_failure(ss,rng.sample(ACTIONS,len(ACTIONS)))
            family(q.want,"after_failure")
        brain=Learned(shared.view,Tail(crossed.values()),Entry())
        rehearsal=[]
        for root in practice:
            acts=[run(arena,events,root,ps,installed.add(Layer("practice",brain,rehearsal=m)),
                      p,f"practice_{m}") for m in range(4)]
            marks=[decision(r,depth,"entry") for r in acts]
            if marks[0] is None:
                assert all(m is None for m in marks)
                assert all(r["trace"]==acts[0]["trace"] for r in acts)
                continue
            s=bits(marks[0]["site"])
            b=marks[0]["proposal"]
            assert all((bits(q["site"]),q["proposal"])==(s,b) for q in marks)
            for r in acts[1:]:
                shared_prefix(acts[0],r,s.tick)
            row=Rehearsal(s,b,tuple(r["result"] for r in acts),tuple(len(r["trace"]) for r in acts))
            rehearsal.append(row)
            events.append(dict(kind="rehearsal",body=asdict(row)))
        complete=Learned(brain.first,brain.tail,Entry(rehearsal))
        drafts={"current":installed,**{m:installed.add(Layer(m,complete)) for m in
                                      ("direct","first_only","blind","immediate","live")}}
        tags={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",tokens=tags,plans={m:z.spec() for m,z in drafts.items()}))
        values,paid=batch(run,arena,events,ps,drafts,p,panel,"panel_")
        chosen=select(values,paid,("direct","first_only","blind","immediate","live","current"))
        role=chosen["role"]
        installed,token=drafts[role],tags[role]
        if role!="current":
            shared=Model()
            crossed={}
        events.append(dict(kind="adopt",decision=chosen,chosen=token))
        batch(run,arena,events,ps,dict(drafts,installed=installed),p,held,"held_")
    counts=Counter()
    for z in events:
        if z["kind"]=="run":
            counts.update({z["role"]:1,"episodes":1,"steps":len(z["trace"])})
    return dict(initial=tag,final=token,worlds=arena.archive(),events=events,counts=counts)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in old_jobs()]


def life(s):
    i,n,*args=s
    ps,base,tag,p,v,f,prior=recover(i,*args)
    z=study(ChangingArena(n),ps,base,tag,p,v,f,C,n)
    z.update(index=i,seed=n,source_seed=prior)
    with (OUT/"data"/f"{n}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as stream:
            json.dump(z,stream,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    counts,pins,code=Counter(),{},1
    try:
        for k in ("run1/exit.json","review1/exit.json","process1/exit.json"):
            assert json.loads((V324/k).read_bytes())["code"]==0
        old=json.loads((V324/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(old["seeds"])
        pins={k:digest(REPO/k) for k in old["inputs"]}
        assert pins==old["inputs"]
        extra=[*(V324/k for k in ("run1/start.json","run1/exit.json","review1/exit.json")),
               *(V324/"run1/data"/f"{C324['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/k for k in ("run_325.py","test_325.py","MODEL.md","contract.json")),
               REPO/"src/rfl_response_crossover_v325/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in extra)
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

