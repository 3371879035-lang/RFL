"""Physically test subsequent continuations and reconsider again after new real observations."""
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
V315=HERE.parent/"prospective_timing_v315"
sys.path.insert(0,str(V315))
from run_315 import (C as C315,Drive as Timed,Choice,Runtime,Session,Identity,H,Risk,ChangingArena,
                     digest,experience,jobs as jobs_315,normalize,proposal,read,recover as old_recover,
                     real_case,verify_wait,mark,roots,rr,select,write)
from rfl_feedback_reconsideration_v316 import KEEP,ACT,WAIT,METHODS,Case,process,fit,ask


C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


@dataclass(frozen=True)
class Layer:
    method: str
    entry: Choice
    late: Choice
    slot: int | None = None


@dataclass(frozen=True)
class Plan:
    base: object
    layers: tuple = ()

    def add(self,layer):
        return Plan(self.base,(*self.layers,layer))

    def script(self,slot):
        return self.add(Layer("experiment",Choice(KEEP),Choice(KEEP),slot))

    def spec(self):
        return dict(base=self.base.spec(),layers=[asdict(p) for p in self.layers])


class Drive:
    def __init__(self,drivers,plan,proposals):
        self.base=Timed(drivers,plan.base,proposals)
        self.layers,self.proposals=plan.layers,proposals
        self.done=[False]*len(self.layers)
        self.slots=[0]*len(self.layers)
        self.first=[None]*len(self.layers)
        self.log=[]

    def act(self,t,x,base,trace):
        a=self.base.act(t,x,base,trace)
        old=self.base.log[-1]
        decisions,edits=[],[]
        if x[-1] and not old["pulses"] and not old["timed"] and not all(self.done):
            b=proposal(self.proposals,x,old["intents"],a)
            if b is not None:
                view=(*x,a,b)
                for i,p in enumerate(self.layers):
                    if self.done[i]:
                        continue
                    k=self.slots[i]
                    self.slots[i]+=1
                    if not k:
                        self.first[i]=(t,a,b)
                    if p.slot is not None:
                        m=ACT if k==p.slot else WAIT
                    elif not k:
                        m=p.entry.read(view)
                    else:
                        v=(*view,*process(self.first[i],trace)) if p.method=="feedback" else view
                        m=p.late.read(v)
                    decisions.append((i,k,a,b,m))
                    self.done[i]=m!=WAIT
                    if m==ACT:
                        edits.append((i,k,a,b))
                        a=b
                        break
        self.log.append(dict(old,rechecks=decisions,edits=edits))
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
    y=asdict(e.finish())
    raw=dict(kind="run",role=role,case=r,route=e.drive.log,fork=e.drive.base.base.core.fork,**y)
    events.append(raw)
    return raw


def marks(row,layer,field="rechecks"):
    return [(t,*d[1:]) for t,r in enumerate(row["route"]) for d in r[field] if d[0]==layer]


def extract(old,trial,layer,slot):
    # All successful/unsuccessful trials have genuine trajectories, even if no extra action occurred.
    q=marks(trial,layer)
    m=marks(trial,layer,"edits")
    a,b=old["trace"],trial["trace"]
    assert old["case"]==trial["case"]
    if not m:
        assert a==b and old["result"]==trial["result"]
        assert len(q)<=slot and all(d[-1]==WAIT for d in q)
        return None
    (t,k,u,v),=m
    assert k==slot and [d[1] for d in q]==list(range(k+1))
    assert all(d[-1]==WAIT for d in q[:-1]) and q[-1]==(t,k,u,v,ACT)
    assert a[:t]==b[:t] and a[t]["at"]["x"]==b[t]["at"]["x"]
    assert (a[t]["at"]["action"],b[t]["at"]["action"])==(u,v)
    assert v not in trial["route"][t]["intents"]
    x=(*a[t]["at"]["x"],u,v)
    first=(q[0][0],*q[0][2:4])
    z=process(first,a[:t]) if k else ()
    return Case(old["case"],k,x,z,(old["result"],trial["result"],None))


def batch(arena,events,programs,plans,proposals,items,tag):
    outcomes,steps={},{}
    for label,p in plans.items():
        rows=[execute(arena,events,r,programs,p,proposals,tag+label) for r in items]
        outcomes[label]=tuple(r["result"] for r in rows)
        steps[label]=sum(len(r["trace"]) for r in rows)
    return outcomes,steps


def recover(i,*args):
    programs,base,token,proposals,warm,parent=old_recover(i,*args)
    history=list(warm)
    archive=read(V315/"run1/data"/f"{C315['seed_start']+i}.json.gz")
    assert archive["initial"]==token and archive["source_seed"]==parent
    entry,late={},{}
    for r in archive["events"]:
        k=r["kind"]
        role=r.get("role")
        if k=="cycle":
            assert token==r["current"]
            normal,now={},{}
            same_scope=token==archive["final"]
            depth=len(base.layers)
        elif role=="ordinary":
            history.extend(experience(r))
            if same_scope:
                normal[r["case"]]=r
        elif role=="scheduled_now" and same_scope:
            root=r["case"]
            now[root]=r
            if (q:=real_case(normal[root],r,depth)) is not None:
                entry[root]=Case(root,0,q.view(),(),q.results)
        elif role=="trial_wait" and same_scope:
            root=r["case"]
            a,b=normal[root],now[root]
            hit=verify_wait(a,b,r,depth)
            q=entry[root]
            entry[root]=replace(q,results=(*q.results[:2],r["result"]))
            if hit:
                t,u,v=hit
                first=mark(b,depth)[:3]
                p=Case(root,1,(*a["trace"][t]["at"]["x"],u,v),
                       process(first,a["trace"][:t]),(a["result"],r["result"],None))
                late[p.key]=p
        elif k=="drafts":
            drafts=r["plans"]
            assert drafts["current"]==base.spec()
        elif k=="adopt":
            name=r["decision"]["role"]
            if name!="current":
                layer=drafts[name]["layers"][-1]
                base=base.add(name,Choice(**layer["choice"]),Risk(history,C315["neighbors"]) if name=="risk" else None)
                assert base.spec()==drafts[name]
            token=r["chosen"]
    assert token==archive["final"]
    row=next(r for r in reversed(archive["events"]) if r.get("role")=="held_installed")
    d=Timed((Runtime(p) for p in programs),base,proposals)
    trace=rr(row).trace
    assert all(d.act(j,v.at.x,v.at.base,trace[:j])==v.at.action for j,v in enumerate(trace))
    assert normalize(d.log)==row["route"]
    return programs,Plan(base),token,proposals,entry,late,archive["seed"]


def banks(arena,w,c):
    return tuple(roots(arena,o+1000*w,c["zones"],c[k]) for o,k in
                 ((4420000,"ordinary_each"),(4520000,"panel_each"),(4620000,"held_each")))


def drafts_for(installed,entry,late,c):
    first,_=fit(entry,"state",c)
    a,ia=fit(late,"state",c)
    b,ib=fit(late,"feedback",c)
    drafts={m:installed.add(Layer(m,first,q)) for m,q in zip(METHODS,(Choice(ACT),a,b),strict=True)}
    return drafts,dict(state=ia,feedback=ib)


def study(arena,programs,anchor,initial,proposals,entry,late,c,seed):
    installed=anchor
    token=initial
    events=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        practice,panel,held=banks(arena,w,c)
        events.append(dict(kind="cycle",wave=w,world=world,current=token,entry=len(entry),late=len(late),
                           practice=practice,panel=panel,held=held))
        depth=len(installed.layers)
        p0,p1=installed.script(0),installed.script(1)
        ordinary={}
        pool={}
        for r in practice:
            a=ordinary[r]=execute(arena,events,r,programs,installed,proposals,"ordinary")
            b=execute(arena,events,r,programs,p0,proposals,"scheduled_first")
            t=execute(arena,events,r,programs,p1,proposals,"scheduled_next")
            p=extract(a,b,depth,0)
            q=extract(a,t,depth,1)
            if p:
                entry[r]=replace(p,results=(*p.results[:2],t["result"]))
            if q:
                assert p is not None
                late[q.key]=q
                if q.possible():
                    pool[q.key]=q
        for k in range(c["questions"]):
            p=ask(late.values(),pool.values(),c,seed+100*w+k)
            if p is None:
                break
            q,v=p
            events.append(dict(kind="question",case=asdict(q),choices=v))
            res=execute(arena,events,q.root,programs,installed.script(q.slot+1),proposals,"extra_wait")
            late[q.key]=replace(q,results=(*q.results[:2],res["result"]))
            nxt=extract(ordinary[q.root],res,depth,q.slot+1)
            del pool[q.key]
            if nxt:
                assert nxt.frame[0]>q.frame[0] and nxt.key not in late
                late[nxt.key]=nxt
                if nxt.possible():
                    pool[nxt.key]=nxt
            events.append(dict(kind="answer",case=asdict(late[q.key]),reached=asdict(nxt) if nxt else None))
        drafts,info=drafts_for(installed,entry.values(),late.values(),c)
        plans={"current":installed,**drafts}
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in METHODS}}
        events.append(dict(kind="drafts",plans={m:p.spec() for m,p in plans.items()},tokens=names,info=info))
        scores,steps=batch(arena,events,programs,plans,proposals,panel,"panel_")
        decision=select(scores,steps,(*METHODS,"current"))
        r=decision["role"]
        installed,token=plans[r],names[r]
        if r!="current":
            entry,late={},{}
        events.append(dict(kind="adopt",decision=decision,chosen=token))
        batch(arena,events,programs,dict(anchor=anchor,base=plans["current"],installed=installed,**drafts),
              proposals,held,"held_")
    n=Counter()
    for r in events:
        if r["kind"]=="run":
            n.update({r["role"]:1,"episodes":1,"steps":len(r["trace"])})
    return dict(events=events,worlds=arena.archive(),counts=n,initial=initial,final=token)


def jobs():
    return [(i,C["seed_start"]+i,*args) for i,_,*args in jobs_315()]


def life(job):
    i,s,*args=job
    programs,anchor,initial,proposals,entry,late,source=recover(i,*args)
    z=study(ChangingArena(s),programs,anchor,initial,proposals,entry,late,C,s)
    z.update(index=i,seed=s,source_seed=source)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as gz:
            json.dump(z,gz,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    total=Counter()
    pins={}
    code=1
    try:
        assert H==14
        for q in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V315/q).read_bytes())["code"]==0
        m=json.loads((V315/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(m["seeds"])
        pins={k:digest(REPO/k) for k in m["inputs"]}
        assert pins==m["inputs"]
        paths=[*(V315/f for f in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V315/"run1/data"/f"{C315['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/f for f in ("run_316.py","test_316.py","MODEL.md","contract.json")),
               REPO/"src/rfl_feedback_reconsideration_v316/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],inputs=pins,contract=C))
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
        write(OUT/"exit.json",dict(code=code,totals=total,elapsed=time.perf_counter()-t,
                                   pins=len(pins),parameter_updates=0))


if __name__=="__main__":
    main()
