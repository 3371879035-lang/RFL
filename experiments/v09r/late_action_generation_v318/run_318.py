"""Test another action at a real post-wait fork, then learn the full continuation."""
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
V317=HERE.parent/"measured_wait_value_v317"
sys.path.insert(0,str(V317))
from run_317 import (C as C317,Drive as Earlier,Layer as EarlierLayer,Choice,Runtime,
                     ChangingArena,H,WAIT,ACT,digest,extract,fit,jobs as old_jobs,
                     marks,normalize,read,recover as old_recover,roots,rr,select,write)
from run_316 import Session,Identity,proposal,process,Case,KEEP
from rfl_late_action_generation_v318 import (ACTIONS,Effect,Reader,Book,Position,Pair,response,
                                             coverage,hypothesis,updated,category)


C=json.loads((HERE/"contract.json").read_bytes())
MODES=("old","coverage","generate")
ARMS=("generate","coverage")
OUT=HERE/"run1"


@dataclass(frozen=True)
class Layer:
    entry: Choice
    late: Choice
    reader: Reader | None = None
    slot: int | None = None
    action: int | None = None

    def spec(self):
        return dict(entry=asdict(self.entry),late=asdict(self.late),slot=self.slot,
                    action=self.action,reader=len(self.reader.rows) if self.reader is not None else None)


@dataclass(frozen=True)
class Plan:
    base: object
    layers: tuple = ()

    def add(self,layer):
        return Plan(self.base,(*self.layers,layer))

    def script(self,k,action=None):
        return self.add(Layer(Choice(KEEP),Choice(KEEP),slot=k,action=action))

    def spec(self):
        return dict(base=self.base.spec(),layers=[r.spec() for r in self.layers])


class Drive:
    def __init__(self,programs,plan,proposals):
        self.base=Earlier((Runtime(p) for p in programs),plan.base,proposals)
        self.layers,self.proposals=plan.layers,proposals
        self.done=[False]*len(self.layers)
        self.seen=[0]*len(self.layers)
        self.first=[None]*len(self.layers)
        self.route=[]

    def act(self,t,x,default,trace):
        a=self.base.act(t,x,default,trace)
        row=self.base.log[-1]
        decisions,edits=[],[]
        if x[-1] and not (row["pulses"] or row["timed"] or row["edits"]) and not all(self.done):
            old=proposal(self.proposals,x,row["intents"],a)
            if old is not None:
                frame=(*x,a,old)
                for i,r in enumerate(self.layers):
                    if self.done[i]:
                        continue
                    k=self.seen[i]
                    self.seen[i]+=1
                    if k==0:
                        self.first[i]=(t,a,old)
                    b=old
                    if r.slot is not None:
                        m=ACT if k==r.slot else WAIT
                        if m==ACT and r.action is not None:
                            b=r.action
                    elif k==0:
                        m=r.entry.read(frame)
                    else:
                        view=(*frame,*process(self.first[i],trace))
                        backup=r.late.read(view)
                        if r.reader is None:
                            m=backup
                        else:
                            b=r.reader.choose(view)
                            m=ACT if b is not None else WAIT if backup==WAIT else KEEP
                    self.done[i]=m!=WAIT
                    decisions.append((i,k,a,old,m,b if m==ACT else None))
                    if m==ACT:
                        edits.append((i,k,a,b))
                        a=b
                        break
        self.route.append(dict(row,answers=decisions,changes=edits))
        return a


class Episode(Session):
    def __init__(self,spec,programs,plan,p):
        super().__init__(spec,Identity(),None)
        self.drive=Drive(programs,plan,p)

    def inspect(self):
        e=super().inspect()
        if e is not None:
            x,j=e
            return replace(x,action=self.drive.act(x.t,x.x,x.base,self.trace)),j
        return None


def execute(arena,events,r,programs,plan,p,role):
    e=Episode(arena.specs[r],programs,plan,p)
    y=asdict(e.finish())
    z=dict(kind="run",case=r,role=role,route=e.drive.route,
           fork=e.drive.base.base.base.core.fork,**y)
    events.append(z)
    return z


def marks18(row,i,field="answers"):
    return [(t,*q[1:]) for t,s in enumerate(row["route"]) for q in s[field] if q[0]==i]


def tested(a,b,i):
    assert a["case"]==b["case"]
    steps=marks18(b,i,"changes")
    if not steps:
        assert (a["trace"],a["result"])==(b["trace"],b["result"])
        return None
    (t,k,old,action),=steps
    q=marks18(b,i)
    assert q[-1][:3]==(t,k,old) and q[-1][4:]==(ACT,action)
    assert all(s[4]==WAIT for s in q[:-1]) and len(q)==k+1
    u,v=a["trace"],b["trace"]
    assert u[:t]==v[:t] and u[t]["at"]["x"]==v[t]["at"]["x"]
    assert (u[t]["at"]["action"],v[t]["at"]["action"])==(old,action) and action!=old
    frame=(*u[t]["at"]["x"],old,q[-1][3])
    h=process((q[0][0],*q[0][2:4]),u[:t]) if k else ()
    return Case(a["case"],k,frame,h,(a["result"],b["result"],None)),action


def effect(q,action):
    return Effect(q.root,q.view("feedback"),action,*q.results[:2])


def local_pair(q,a,b):
    t=q.frame[0]
    x,y=a["trace"][t],b["trace"][t]
    return Pair(q.root,(*q.frame[:9],*q.process),x["at"]["action"],y["at"]["action"],response(x),response(y))


def position(q,old):
    t=q.frame[0]
    a,b=q.frame[9:11]
    y=old["trace"][t]
    assert y["at"]["action"]==b
    return Position(q.root,t,(*q.frame[:9],*q.process),b,tuple(x for x in ACTIONS if x not in (a,b)),
                    response(y),3^old["result"],0)


def recover(i,*args):
    programs,base,tag,p,warm,source=old_recover(i,*args)
    prior=read(V317/"run1/data"/f"{C317['seed_start']+i}.json.gz")
    assert prior["initial"]==tag and prior["source_seed"]==source
    book=dict(warm) if tag==prior["final"] else {}
    observations={}
    for e in prior["events"]:
        k=e["kind"]
        role=e.get("role")
        if k=="cycle":
            assert tag==e["current"]
            depth=len(base.layers)
            same=tag==prior["final"]
            real={}
        elif role in ("dev_base","ordinary"):
            real[e["case"]]=e
        elif role in ("dev_force","entry_force"):
            a=real[e["case"]]
            q=extract(a,e,depth,1)
            if q:
                observations[q.key]=local_pair(q,a,e)
                if same:
                    book[q.key]=q
        elif k=="question" and same:
            q=book[e["case"]["root"],e["case"]["slot"]]
            assert normalize(asdict(q))==e["case"]
        elif role=="dev_delay" and same:
            book[q.key]=replace(q,results=(*q.results[:2],e["result"]))
            r=extract(real[q.root],e,depth,q.slot+1)
            if r:
                book[r.key]=r
        elif role=="entry_own" and same:
            m=marks(e,depth,"edits")
            if m:
                r=extract(real[e["case"]],e,depth,m[0][1])
                if r.key not in book:
                    book[r.key]=r
        elif k=="drafts":
            d=e["plans"]
            assert d["current"]==base.spec()
        elif k=="adopt":
            role=e["decision"]["role"]
            if role!="current":
                x=d[role]["layers"][-1]
                base=base.add(EarlierLayer(x["method"],Choice(**x["entry"]),Choice(**x["late"]),x["slot"]))
                assert base.spec()==d[role]
            tag=e["chosen"]
    assert tag==prior["final"]
    row=next(e for e in reversed(prior["events"]) if e.get("role")=="held_installed")
    d=Earlier((Runtime(p0) for p0 in programs),base,p)
    trace=rr(row).trace
    assert all(d.act(j,v.at.x,v.at.base,trace[:j])==v.at.action for j,v in enumerate(trace))
    assert normalize(d.log)==row["route"]
    return programs,Plan(base),tag,p,book,tuple(observations.values()),prior["seed"]


def banks(arena,w,c):
    return tuple(roots(arena,b+1000*w,c["zones"],c[k]) for b,k in
                 ((5120000,"development_each"),(5220000,"practice_each"),
                  (5320000,"panel_each"),(5420000,"held_each")))


def choose_questions(pool,n,seed):
    items=list(pool)
    Random(seed).shuffle(items)
    return sorted(items,key=lambda z:(z.results[1]==3,z.results[1]==z.results[0]))[:n]


def compare_new(a,f,z,i,b,q):
    r,action=tested(a,z,i)
    assert action==b and (r.slot,r.frame,r.process)==(q.slot,q.frame,q.process)
    return effect(r,b),local_pair(r,a,z),local_pair(r,f,z)


def batch(arena,events,ps,plans,p,roots,label):
    returns,steps={},{}
    for m,plan in plans.items():
        rows=[execute(arena,events,r,ps,plan,p,label+m) for r in roots]
        returns[m]=tuple(x["result"] for x in rows)
        steps[m]=sum(len(x["trace"]) for x in rows)
    return returns,steps


def study(arena,ps,anchor,tag,proposals,book,observations,c,seed):
    installed,token=anchor,tag
    starter=[effect(q,q.frame[10]) for q in book.values()]
    ledger={m:list(starter) for m in ARMS}
    processes={m:Book(observations) for m in ARMS}
    trust=.5
    e=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        dev,practice,panel,held=banks(arena,w,c)
        e.append(dict(kind="cycle",wave=w,world=world,current=token,prior=len(book),
                      dev=dev,practice=practice,panel=panel,held=held))
        depth=len(installed.layers)
        first,force=installed.script(0),installed.script(1)
        actual,pool={},[]
        for r in dev:
            a=execute(arena,e,r,ps,installed,proposals,"dev_base")
            b=execute(arena,e,r,ps,force,proposals,"dev_old")
            actual[r]=a,b
            f=tested(a,b,depth)
            if f:
                q,action=f
                assert q.slot==1 and action==q.frame[10]
                book[q.key]=q
                for m in ARMS:
                    processes[m].add(local_pair(q,a,b))
                    ledger[m].append(effect(q,action))
                if q.possible():
                    pool.append(q)
        for j,q in enumerate(choose_questions(pool,c["questions"],seed+w)):
            a,f=actual[q.root]
            p=position(q,f)
            random=seed+100*w+j
            pred=hypothesis(processes["generate"],p,trust,c,random)
            plan={"generate":pred["action"],"coverage":coverage(processes["coverage"],p,random)}
            shared=plan["generate"]==plan["coverage"]
            e.append(dict(kind="question",case=asdict(q),prior=pred,actions=plan))
            done={}
            for m,b in plan.items():
                if b not in done:
                    t=execute(arena,e,q.root,ps,installed.script(1,b),proposals,"test_shared" if shared else "test_"+m)
                    done[b]=compare_new(a,f,t,depth,b,q)
                r,left,right=done[b]
                ledger[m].append(r)
                processes[m].add(left)
                processes[m].add(right)
                if m=="generate":
                    trust=updated(pred,category(right.left,right.right))
            e.append(dict(kind="answer",facts={m:asdict(done[b][0]) for m,b in plan.items()},trust=trust))
        old,info=fit(book.values(),"feedback",c)
        readers={m:Reader(ledger[m],c["neighbors"]) for m in ARMS}
        readers["old"]=None
        e.append(dict(kind="freeze",old=asdict(old),info=info,
                      counts={m:len(p.rows) for m,p in readers.items() if p is not None}))
        waiting={m:installed.add(Layer(Choice(WAIT),old,readers[m])) for m in MODES}
        entries={m:[] for m in MODES}
        for r in practice:
            a=execute(arena,e,r,ps,installed,proposals,"ordinary")
            n=execute(arena,e,r,ps,first,proposals,"entry_first")
            fact=tested(a,n,depth)
            for m,p in waiting.items():
                z=execute(arena,e,r,ps,p,proposals,"entry_"+m)
                if fact:
                    q,action=fact
                    assert q.slot==0 and action==q.frame[10]
                    o=marks18(n,depth)[0]
                    assert marks18(z,depth)[0]==(*o[:4],WAIT,None)
                    entries[m].append(replace(q,results=(*q.results[:2],z["result"])))
                else:
                    assert z["trace"]==a["trace"] and z["result"]==a["result"]
        plans={"current":installed}
        for m in MODES:
            first_read,_=fit(entries[m],"state",c)
            plans[m]=installed.add(Layer(first_read,old,readers[m]))
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        e.append(dict(kind="drafts",plans={m:x.spec() for m,x in plans.items()},tokens=names))
        results,paid=batch(arena,e,ps,plans,proposals,panel,"panel_")
        q=select(results,paid,(*MODES,"current"))
        m=q["role"]
        installed,token=plans[m],names[m]
        if m!="current":
            book={}
            ledger={k:[] for k in ARMS}
        e.append(dict(kind="adopt",decision=q,chosen=token))
        batch(arena,e,ps,dict(anchor=anchor,base=plans["current"],installed=installed,
                **{m:plans[m] for m in MODES}),proposals,held,"held_")
    counts=Counter()
    for z in e:
        if z["kind"]=="run":
            counts.update({z["role"]:1,"episodes":1,"steps":len(z["trace"])})
    return dict(events=e,worlds=arena.archive(),counts=counts,initial=tag,final=token)


def jobs():
    return [(i,C["seed_start"]+i,*rest) for i,_,*rest in old_jobs()]


def life(job):
    i,s,*args=job
    ps,base,tag,p,book,seen,source=recover(i,*args)
    d=study(ChangingArena(s),ps,base,tag,p,book,seen,C,s)
    d.update(index=i,seed=s,source_seed=source)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(d,f,separators=(",",":"),allow_nan=False)
    return d["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    pins={}
    counts=Counter()
    code=1
    try:
        assert H==14
        for q in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V317/q).read_bytes())["code"]==0
        m=json.loads((V317/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(m["seeds"])
        pins={k:digest(REPO/k) for k in m["inputs"]}
        assert pins==m["inputs"]
        paths=[*(V317/q for q in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V317/"run1/data"/f"{C317['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/q for q in ("run_318.py","test_318.py","MODEL.md","contract.json")),
               REPO/"src/rfl_late_action_generation_v318/__init__.py"]
        pins.update((str(q.relative_to(REPO)),digest(q)) for q in paths)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],inputs=pins,contract=C))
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
        write(OUT/"exit.json",dict(code=code,totals=counts,elapsed=time.perf_counter()-t,
                                   pins=len(pins),parameter_updates=0))


if __name__=="__main__":
    main()
