"""Follow actual recurrences, learn which responses to try, and verify whole controllers."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass,replace
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V307=HERE.parent/"causal_scope_v307"
sys.path.insert(0,str(V307))
from run_307 import (OLD,V306,V301,ChangingArena,Identity,Memory,Patch,Pilot,candidates,describe,
                     digest,donor_book,inherit,normalize,question,restore,roots,rr,select,write)
from arena import Session
from rfl_causal_scope import ACTIONS,GOALS,Hypothesis,Move,fact
from rfl_practice import Boundary
from rfl_recurrence import Book,Evidence,arrived,entry_records,loss_after,subset_value

C=json.loads((HERE/"contract.json").read_bytes())
OLD307=json.loads((V307/"contract.json").read_bytes())
OUT=HERE/"run1"


@dataclass(frozen=True)
class Trial:
    parent: object
    suffix: object
    moves: tuple


@dataclass(frozen=True)
class Controller:
    parent: object
    suffix: object
    entry: Book
    continuation: Book
    role: str
    token: str


class Drive:
    def __init__(self,p):
        self.p=p
        self.origin=None
        if isinstance(p,(Controller,Trial)):
            self.parent=Drive(p.parent)
            self.suffix=Drive(p.suffix)
        else:
            self.old=Pilot(p)
        self.plan=dict(p.moves) if isinstance(p,Trial) else None

    def act(self,t,x,base,prefix):
        p=self.p
        if isinstance(p,Trial):
            driver=self.parent if t<=p.moves[0][0] else self.suffix
            a,log=driver.act(t,x,base,prefix)
            if t not in self.plan:
                return a,log
            b=self.plan[t]
            return b,dict(kind="trial",tick=t,prior=a,action=b)
        if not isinstance(p,Controller):
            return self.old.decide(t,x,base,prefix)
        if self.origin is None:
            a,log=self.parent.act(t,x,base,prefix)
            move=p.entry.best(x,a,x[-1],())
            if move is not None:
                b,g,v,seen=move
                self.origin=t,a,b,g
                return b,dict(kind="entry",token=p.token,tick=t,prior=a,action=b,goal=g,read=move)
            return a,log
        a,_=self.suffix.act(t,x,base,prefix)
        g=self.origin[3]
        if p.role=="first_only" or not x[-1]&g:
            return a,None
        state,response=arrived(x,self.origin,prefix[self.origin[0]],prefix[-1])
        move=p.continuation.best(state,a,g,response)
        if move is None:
            return a,None
        b=self.origin[2] if p.role=="repeat" else move[0]
        return b,dict(kind="follow",token=p.token,tick=t,prior=a,action=b,
                      goal=g,read=move,state=state,response=response)


class Episode(Session):
    def __init__(self,spec,p):
        super().__init__(spec,Identity(),None)
        self.driver=Drive(p)
        self.edits=[]

    def inspect(self):
        obj=super().inspect()
        if obj is None:
            return None
        visit,job=obj
        a,e=self.driver.act(visit.t,visit.x,visit.base,self.trace)
        if e is not None:
            self.edits.append(e)
        return replace(visit,action=a),job


def read(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def decode(live,suffix,desc):
    if "moves" not in desc or "parent" not in desc or "ungated" not in desc:
        assert normalize(describe(live))==desc
        return live
    moves=[]
    for e in desc["moves"]:
        q=e["idea"]
        h=Hypothesis(q["action"],q["goal"],Boundary(**q["cut"]) if q["cut"] else None,
            q["side"],tuple(q["weights"]),tuple(q["support"]),q["relative_evidence"])
        moves.append(Move(e["tried"],h,tuple(e["helped"]),tuple(e["counts"])))
    return Patch(decode(live,suffix,desc["parent"]),suffix,tuple(moves),desc["ungated"])


def archive_memory(data,prior,c):
    mem=Memory(prior,c,True)
    entry=[]
    q=None
    for e in data["events"]:
        if e.get("arm")!="scope":
            continue
        k=e["kind"]
        if k=="run" and e["role"] in ("ordinary","contrast_new","contrast_old"):
            mem.receive(e)
        elif k=="question":
            q=e
        elif k=="answer":
            r=e["paired"]
            entry.append(entry_records(e["root"],tuple(r["x"]),r["old"]["action"],r["new"]["action"],
                                       q["target"],r["old"]["lost"],r["new"]["lost"]))
    return mem,entry


def execute(arena,events,root,actor,role):
    sim=Episode(arena.specs[root],actor)
    row=dict(kind="run",case=root,role=role,**asdict(sim.finish()),edits=sim.edits)
    events.append(row)
    return row


@dataclass(frozen=True)
class Node:
    root: int
    index: int
    origin: tuple
    sequence: tuple
    raw: dict
    trace: tuple
    failure: int


def recovery_node(index,root,origin,seq,raw,after):
    g=origin[3]
    stop=loss_after(raw,g,after)
    if not raw["result"]&g and stop is not None:
        return Node(root,index,origin,seq,raw,rr(raw).trace,stop)
    return None


def practice_entry(arena,events,cur,suffix,mem,entry,ordinary,c):
    pool={r:candidates(q) for r,q in ordinary.items() if candidates(q)}
    nodes=[]
    for _ in range(min(c["entry_queries"],len(pool))):
        q=question(mem.reading(),pool)
        r,t,x,a,b,g=(q[k] for k in ("root","tick","x","original","alternate","target"))
        pool.pop(r)
        origin=(t,a,b,g)
        events.append(dict(kind="entry_question",proposal=q))
        ref=execute(arena,events,r,Trial(cur,suffix,((t,a),)),"entry_reference")
        alt=execute(arena,events,r,Trial(cur,suffix,((t,b),)),"entry_trial")
        u,v=(fact(r,q["trace"][t]) for q in (ref,alt))
        assert ref["trace"][:t]==alt["trace"][:t]==ordinary[r]["trace"][:t]
        assert u.x==v.x==x and (u.action,v.action)==(a,b)
        e=entry_records(r,x,a,b,g,u.lost,v.lost)
        entry.append(e)
        mem.receive(ref)
        mem.receive(alt)
        node=recovery_node(len(events),r,origin,((t,b),),alt,t) if u.lost&g and not v.lost&g else None
        events.append(dict(kind="entry_answer",root=r,evidence=asdict(e),kept_step=bool(u.lost&g and not v.lost&g),
                           node=node.index if node else None,recurrence=node.failure if node else None))
        if node:
            nodes.append(node)
    return nodes


def follow_question(nodes,used,basis,estimate):
    best=None
    for node in nodes:
        g=node.origin[-1]
        for t in range(node.sequence[-1][0]+1,node.failure+1):
            at=node.trace[t].at
            x,a=at.x,at.action
            if not x[-1]&g:
                continue
            frame,response=arrived(x,node.origin,node.trace[node.origin[0]],node.trace[t-1])
            pa=basis.read(x,a,g)[2]
            other=3^g
            for b in ACTIONS:
                if b==a or (node.index,t,b) in used:
                    continue
                pb=basis.read(x,b,g)[2]
                trade=max(0.,basis.read(x,b,other)[2]-basis.read(x,a,other)[2]) if x[-1]&other else 0.
                v,seen=estimate.estimate(frame,a,b,g,response,exclude=node.root)
                # Reward neither delay nor editing; select a question near a real open failure.
                priority=(len(node.sequence),(.25+pa-pb-trade+v)/(1+node.failure-t))
                if best is None or priority>best[0]:
                    q=dict(node=node.index,root=node.root,tick=t,prior=a,alternate=b,goal=g,
                           recurrence=node.failure,sequence=node.sequence,state=frame,response=response,
                           next_risk=(pa,pb),heldout_support=seen,estimated_effect=v)
                    best=priority,node,q
    return (best[1],best[2]) if best else None


def practice_follow(arena,events,cur,suffix,mem,nodes,follow,c):
    used=set()
    for _ in range(c["follow_queries"]):
        possible=follow_question(nodes,used,mem.reading(),Book(follow,c["neighbors"],True))
        if possible is None:
            break
        node,q=possible
        r,t,b,g=q["root"],q["tick"],q["alternate"],q["goal"]
        used.add((node.index,t,b))
        events.append(dict(kind="follow_question",proposal=q))
        seq=(*node.sequence,(t,b))
        alt=execute(arena,events,r,Trial(cur,suffix,seq),"follow_trial")
        ref=node.raw
        assert ref["trace"][:t]==alt["trace"][:t]
        at=alt["trace"][t]["at"]
        assert at["action"]==b and tuple(at["x"])==node.trace[t].at.x
        v=Evidence(r,q["prior"],g,b,q["state"],q["response"],subset_value(ref["result"],alt["result"]))
        follow.append(v)
        mem.receive(alt)
        f=recovery_node(len(events),r,node.origin,seq,alt,t)
        child=f if f and f.failure>node.failure else None
        events.append(dict(kind="follow_answer",root=r,evidence=asdict(v),base=node.index,
                           outcomes=(ref["result"],alt["result"]),changed_tick=t,
                           recurrence=f.failure if f else None,child=child.index if child else None))
        if child:
            nodes.append(child)


def fingerprint(rows):
    return sha256(json.dumps([asdict(x) for x in rows],separators=(",",":")).encode()).hexdigest()


def follow_drafts(current,suffix,entry,follow,c,seed,wave):
    start=Book(entry,c["neighbors"],False)
    full=Book(follow,c["neighbors"],True)
    simple=Book(follow,c["neighbors"],False)
    return {role:Controller(current,suffix,start,simple if role=="state_only" else full,role,
                            f"{seed}:{wave}:{role}") for role in c["drafts"]}


def make_panel(arena,events,variants,roots_,seed):
    got={k:[] for k in variants}
    cost=Counter()
    for x in roots_:
        for k,v in variants.items():
            r=execute(arena,events,x,v,"panel_"+k)
            got[k].append(r["result"])
            cost[k]+=len(r["trace"])
    order=list(variants)
    Random(seed).shuffle(order)
    return select({k:tuple(v) for k,v in got.items()},dict(cost),order)


def study(arena,initial,suffix,mem,entry,c,seed):
    events=[]
    current=initial
    name="inherited"
    follow=[]
    for wave,phase in enumerate(c["worlds"]):
        arena.set_world(phase)
        events.append(dict(kind="cycle",wave=wave,world=phase,current=name))
        ordinary={}
        for r in roots(arena,2020000+wave*1000,c["zones"],c["ordinary_each"]):
            raw=execute(arena,events,r,current,"ordinary")
            ordinary[r]=raw
            mem.receive(raw)
        nodes=practice_entry(arena,events,current,suffix,mem,entry,ordinary,c)
        practice_follow(arena,events,current,suffix,mem,nodes,follow,c)
        proposed=follow_drafts(current,suffix,entry,follow,c,seed,wave)
        events.append(dict(kind="drafts",current=name,entry_count=len(entry),follow_count=len(follow),
                           entry=fingerprint(entry),follow=fingerprint(follow),
                           tokens={k:p.token for k,p in proposed.items()}))
        variants={"current":current,**proposed}
        panel=roots(arena,2120000+wave*1000,c["zones"],c["panel_each"])
        verdict=make_panel(arena,events,variants,panel,seed+wave)
        choice=verdict["role"]
        current=variants[choice]
        if choice!="current":
            name=proposed[choice].token
        events.append(dict(kind="adopt",decision=verdict,chosen=name))
        held={"inherited":initial,"installed":current,**proposed}
        for r in roots(arena,2220000+wave*1000,c["zones"],c["held_each"]):
            for a,p in held.items():
                execute(arena,events,r,p,"held_"+a)
    counts=Counter()
    for r in events:
        if r["kind"]=="run":
            counts["episodes"]+=1
            counts["steps"]+=len(r["trace"])
            counts[r["role"]]+=1
    return dict(events=events,worlds=arena.archive(),counts=counts,final=name)


def life(job):
    i,s,source,meta,donor=job
    former=OLD307["seed_start"]+i
    historic=read(V306/"run1/data"/f"{OLD['seed_start']+i}.json.gz")
    old,prior=inherit(historic,source,meta,donor)
    suffix=restore(source,meta,OLD,donor)[1].backbone
    data=read(V307/"run2/data"/f"{former}.json.gz")
    assert data["previous_seed"]==historic["seed"]
    initial=decode(old,suffix,data["final"]["scope"])
    assert normalize(describe(initial))==data["final"]["scope"]
    trace=rr(next(v for v in reversed(data["events"]) if v["kind"]=="run" and
                  v["role"]=="held" and v["arm"]=="scope")).trace
    drive=Drive(initial)
    assert all(drive.act(j,z.at.x,z.at.base,trace[:j])[0]==z.at.action for j,z in enumerate(trace))
    mem,entry=archive_memory(data,prior,C)
    result=study(ChangingArena(s),initial,suffix,mem,entry,C,s)
    result.update(seed=s,index=i,source_seed=former)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as handle:
        with gzip.open(handle,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(result,f,separators=(",",":"),allow_nan=False)
    return result["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    began=time.perf_counter()
    code=1
    totals=Counter()
    pins={}
    try:
        for f in ("run2/exit.json","review_launch1/exit.json"):
            assert json.loads((V307/f).read_bytes())["code"]==0
        v307=json.loads((V307/"run2/start.json").read_bytes())
        src=json.loads((V306/"run1/start.json").read_bytes())
        catalog=json.loads((V301/"run1/start.json").read_bytes())["prior"]
        meta=src["prior"][:C["life_count"]]
        assert len(meta)==len(v307["seeds"])==C["life_count"]
        donors={x:donor_book(catalog,x) for x in {r["ancestor"] for r in meta}}
        files=[*(V307/f for f in ("run2/start.json","run2/exit.json","review_launch1/exit.json")),
               *(V307/"run2/data"/f"{OLD307['seed_start']+i}.json.gz" for i in range(len(meta))),
               *(HERE/f for f in ("run_308.py","test_308.py","contract.json","MODEL.md")),
               REPO/"src/rfl_recurrence/__init__.py"]
        pins={f:digest(REPO/f) for f in v307["inputs"]}
        assert pins==v307["inputs"]
        pins.update((str(f.relative_to(REPO)),digest(f)) for f in files)
        jobs=[(i,C["seed_start"]+i,src["sources"][p["source"]],p,donors[p["ancestor"]]) for i,p in enumerate(meta)]
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(r[:2]) for r in jobs]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as ex:
            for j,r in zip(jobs,ex.map(life,jobs),strict=True):
                print(j[1],r["episodes"],r["steps"],flush=True)
                totals.update(r)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/f)==pin for f,pin in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,elapsed=time.perf_counter()-began,
                                   parameter_updates=0,pins=len(pins)))


if __name__=="__main__":
    main()
