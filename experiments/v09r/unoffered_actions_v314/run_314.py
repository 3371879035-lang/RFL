"""Propose, physically test, and possibly retain actions outside every existing intent."""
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
V313=HERE.parent/"revisable_policy_v313"
sys.path.insert(0,str(V313))
from run_313 import (C as C313,Drive as Core,Plan as CorePlan,Choice,Runtime,Session,Identity,
                     ChangingArena,digest,jobs as old_jobs,load_programs,normalize,read,
                     recover as prior_choice,roots,rr,select,write)
from rfl_revisable_policy_v313 import Fact,Pattern,Rule,learn,questions as handover_questions
from rfl_unoffered_actions_v314 import ACTIONS,Book,Pair,category,coverage,experiment,note,positions,response,updated
from dispatch import H


C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
MODES=("hypothesis","coverage")


def decode_rule(v):
    return Rule(Pattern(**p) for p in v)


def decode_core(p):
    return CorePlan(Choice(**p["choice"]),tuple(map(decode_rule,p["layers"])))


@dataclass(frozen=True)
class Plan:
    core: CorePlan
    layers: tuple = ()

    def extend(self,r):
        return Plan(self.core,(*self.layers,r))

    def spec(self):
        return normalize(dict(core=self.core.spec(),layers=[[asdict(p) for p in r.patterns] for r in self.layers]))


class Drive:
    def __init__(self,drivers,plan,trial=None):
        self.core=Core(drivers,plan.core)
        self.layers=plan.layers
        self.used=[False]*len(self.layers)
        self.trial=trial
        self.log=[]

    def act(self,t,x,base,prefix):
        a=self.core.act(t,x,base,prefix)
        row=self.core.log[-1]
        allowed=[b for b in ACTIONS if b not in row["intents"]]
        pulses=()
        if x[-1]:
            for i,r in enumerate(self.layers):
                if self.used[i]:
                    continue
                qs=[]
                for b in allowed:
                    if (p:=r.by_edge.get((a,b))) is not None and (v:=p.predict((*x,a,b),()))>0:
                        qs.append((v,-b,p))
                if qs:
                    _,_,p=max(qs)
                    self.used[i]=True
                    pulses=((i,a,p.target,p.axis),)
                    a=p.target
                    break
        q=self.trial
        if q is not None and t==q.tick:
            assert not pulses and a==q.start and q.target in allowed and q.state==(*x,a,q.target)
            pulses=((-1,a,q.target,-1),)
            a=q.target
        self.log.append(dict(row,pulses=pulses))
        return a


class Episode(Session):
    def __init__(self,spec,programs,plan,trial):
        super().__init__(spec,Identity(),None)
        self.drive=Drive((Runtime(p) for p in programs),plan,trial)

    def inspect(self):
        z=super().inspect()
        if z is not None:
            at,job=z
            return replace(at,action=self.drive.act(at.t,at.x,at.base,self.trace)),job
        return None


def execute(arena,events,r,programs,plan,role,trial=None):
    x=Episode(arena.specs[r],programs,plan,trial)
    end=asdict(x.finish())
    row=dict(kind="run",role=role,case=r,route=x.drive.log,fork=x.drive.core.fork,**end)
    events.append(row)
    return row


def comparison(old,new,q):
    t=q.tick
    a,b=old["trace"],new["trace"]
    assert a[:t]==b[:t] and old["route"][:t]==new["route"][:t]
    assert new["case"]==old["case"]==q.root
    assert a[t]["at"]["x"]==b[t]["at"]["x"]
    assert (a[t]["at"]["action"],b[t]["at"]["action"])==(q.start,q.target)
    assert q.target not in old["route"][t]["intents"]
    assert tuple(map(tuple,new["route"][t]["pulses"]))==((-1,q.start,q.target,-1),)
    assert not any(e[0]<0 for i,r in enumerate(new["route"]) if i!=t for e in r["pulses"])
    p=Pair(q.root,tuple(a[t]["at"]["x"]),q.start,q.target,response(a[t]),response(b[t]))
    return p,Fact(q,old["result"],new["result"])


def batch(arena,events,programs,plans,to,label):
    rep,steps={},{}
    for name,p in plans.items():
        rows=[execute(arena,events,r,programs,p,label+name) for r in to]
        rep[name]=tuple(row["result"] for row in rows)
        steps[name]=sum(len(row["trace"]) for row in rows)
    return rep,steps


def recover(i,source,meta,donor):
    programs,v312=load_programs(i,source,meta,donor)
    anchor,token=prior_choice(v312,programs)
    v313=read(V313/"run1/data"/f"{C313['seed_start']+i}.json.gz")
    assert v313["source_seed"]==v312["seed"] and v313["initial"]==token
    memory=[]
    for e in v313["events"]:
        if e["kind"]=="cycle":
            normal={}
            assert e["current"]==token
        elif e["kind"]=="run" and e["role"]=="ordinary":
            normal[e["case"]]=e
        elif e["kind"]=="run" and e["role"]=="trial":
            trial=e
        elif e["kind"]=="answer":
            q=e["fact"]["question"]
            root,t=q["root"],q["tick"]
            a,b=normal[root]["trace"],trial["trace"]
            assert trial["case"]==root and a[:t]==b[:t] and a[t]["at"]["x"]==b[t]["at"]["x"]
            memory.append(Pair(root,tuple(a[t]["at"]["x"]),a[t]["at"]["action"],b[t]["at"]["action"],
                               response(a[t]),response(b[t])))
        elif e["kind"]=="drafts":
            moves=e["plans"]
            assert moves["current"]==anchor.spec()
        elif e["kind"]=="adopt":
            anchor,token=decode_core(moves[e["decision"]["role"]]),e["chosen"]
    assert v313["final"]==token
    old=next(r for r in reversed(v313["events"]) if r.get("role")=="held_installed")
    d=Core((Runtime(p) for p in programs),anchor)
    tape=rr(old).trace
    assert all(d.act(t,v.at.x,v.at.base,tape[:t])==v.at.action for t,v in enumerate(tape))
    assert normalize(d.log)==old["route"]
    return programs,Plan(anchor),token,memory,v313["seed"]


def tasks(arena,w,c):
    return tuple(roots(arena,offset+1000*w,c["zones"],c[k])
                 for offset,k in ((3820000,"ordinary_each"),(3920000,"panel_each"),(4020000,"held_each")))


def agenda(rows,n,seed):
    pool=[]
    rng=Random(seed)
    for r,row in rows.items():
        if row["result"]==3:
            continue
        seq=list(positions(row))
        rng.shuffle(seq)
        if seq:
            pool.append((not handover_questions(row),min(seq,key=lambda p:p.gap)))
    rng.shuffle(pool)
    return tuple(sorted(pool,key=lambda q:not q[0])[:n])


def study(arena,programs,anchor,tag,warm,c,seed):
    installed,token=anchor,tag
    working=list(warm)
    books={m:Book(warm) for m in MODES}
    evidence={m:[] for m in MODES}
    trust=.5
    events=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        practice,panel,held=tasks(arena,w,c)
        no_updates=Book(working)
        original_trust=trust
        events.append(dict(kind="cycle",wave=w,world=world,current=token,practice=practice,panel=panel,held=held,
                           trust=trust,learnt=[len(evidence[k]) for k in MODES]))
        ordinary={r:execute(arena,events,r,programs,installed,"ordinary") for r in practice}
        for row in ordinary.values():
            if (b:=note(row,seed)) is not None:
                for store in evidence.values():
                    store.append(b)
                events.append(dict(kind="bound",fact=asdict(b)))
        qset=agenda(ordinary,c["questions"],seed+w)
        for j,(opened,p) in enumerate(qset):
            random=seed+100*w+j
            chosen=experiment(books["hypothesis"],p,trust,c,random)
            fixed=experiment(no_updates,p,original_trust,c,random)["action"]
            actual={"hypothesis":chosen["action"],"coverage":coverage(books["coverage"],p,random)}
            events.append(dict(kind="question",prefix=asdict(p),prior=chosen,without_updates=fixed,
                               choices=actual,new_reach=opened))
            real={}
            q_case=ordinary[p.root]
            same=len(set(actual.values()))==1
            for m,b in actual.items():
                q=p.to_query(b)
                if b not in real:
                    r=execute(arena,events,p.root,programs,installed,"trial_shared" if same else "trial_"+m,q)
                    real[b]=comparison(q_case,r,q)
            ans={}
            for m,b in actual.items():
                v,f=real[b]
                ans[m]=dict(process=asdict(v),whole=asdict(f))
                books[m].add(v)
                evidence[m].append(f)
                if m=="hypothesis":
                    trust=updated(chosen,category(v.left,v.right))
                    working.append(v)
            events.append(dict(kind="answer",answers=ans,trust=trust))
        drafts={m:installed.extend(learn(evidence[m],"state")) for m in MODES}
        plans={"current":installed,**drafts}
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",plans={m:p.spec() for m,p in plans.items()},tokens=names))
        vals,paid=batch(arena,events,programs,plans,panel,"panel_")
        v=select(vals,paid,(*MODES,"current"))
        role=v["role"]
        installed,token=plans[role],names[role]
        if role!="current":
            evidence={m:[] for m in MODES}
        events.append(dict(kind="adopt",decision=v,chosen=token))
        batch(arena,events,programs,dict(anchor=anchor,base=plans["current"],installed=installed,**drafts),held,"held_")
    n=Counter()
    for r in events:
        if r["kind"]=="run":
            n.update({r["role"]:1,"episodes":1,"steps":len(r["trace"])})
    return dict(events=events,worlds=arena.archive(),counts=n,final=token,initial=tag,warm=len(warm))


def jobs():
    return [(i,C["seed_start"]+i,*args) for i,_,*args in old_jobs()]


def life(job):
    i,s,*args=job
    programs,anchor,tag,history,parent=recover(i,*args)
    z=study(ChangingArena(s),programs,anchor,tag,history,C,s)
    z.update(index=i,seed=s,source_seed=parent)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as gz:
            json.dump(z,gz,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    time0=time.perf_counter()
    code=1
    pins={}
    total=Counter()
    try:
        assert H==14
        for q in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V313/q).read_bytes())["code"]==0
        prev=json.loads((V313/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(prev["seeds"])
        pins={k:digest(REPO/k) for k in prev["inputs"]}
        assert pins==prev["inputs"]
        paths=[*(V313/q for q in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V313/"run1/data"/f"{C313['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/q for q in ("run_314.py","test_314.py","contract.json","MODEL.md")),
               REPO/"src/rfl_unoffered_actions_v314/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[j[:2] for j in work]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                print(j[1],n["episodes"],n["steps"],flush=True)
                total.update(n)
        assert total["episodes"]<=C["max_episodes"] and total["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=total,pins=len(pins),parameter_updates=0,
                                   elapsed=time.perf_counter()-time0))


if __name__=="__main__":
    main()
