"""Compare interventions under their own continuation, then learn applicability."""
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
V308=HERE.parent/"recurrence_feedback_v308"
sys.path.insert(0,str(V308))
from run_308 import (C as OLD308,OLD307,OLD,V306,V307,V301,ChangingArena,Identity,Drive,
                     archive_memory,decode,describe,digest,donor_book,Evidence,fingerprint,
                     follow_drafts,inherit,normalize,read,restore,roots,rr,select,write)
from arena import Session
from rfl_causal_scope import ACTIONS,GOALS
from rfl_recurrence import subset_value
from rfl_policy_context import Contrast,Credit,view

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


@dataclass(frozen=True)
class Revised:
    parent: object
    credit: Credit
    token: str


@dataclass(frozen=True)
class Probe:
    parent: object
    suffix: object
    tick: int
    a: int
    own: bool


class Driver:
    def __init__(self,program):
        self.program=program
        if isinstance(program,(Revised,Probe)):
            self.parent=Driver(program.parent)
            if isinstance(program,Probe) and not program.own:
                self.suffix=Driver(program.suffix)
        else:
            self.old=Drive(program)

    def act(self,t,x,base,prefix):
        p=self.program
        if not isinstance(p,(Revised,Probe)):
            return self.old.act(t,x,base,prefix)
        if isinstance(p,Probe) and t>p.tick and not p.own:
            return self.suffix.act(t,x,base,prefix)
        a,e=self.parent.act(t,x,base,prefix)
        if isinstance(p,Probe):
            if t==p.tick:
                assert e is not None and e.get("kind")=="follow"
                return p.a,dict(kind="probe",tick=t,proposal=a,action=p.a,own=p.own)
            return a,e
        if e is None or e.get("kind")!="follow":
            return a,e
        q=p.credit.read(view(e),a,e["goal"])
        if q is None:
            return a,e
        b=q[0]
        proof=dict(token=p.token,proposal=a,action=b,receipt=q)
        return b,dict(e,action=b,revisions=(*e.get("revisions",()),proof))


class Episode(Session):
    def __init__(self,spec,program):
        super().__init__(spec,Identity(),None)
        self.driver=Driver(program)
        self.edits=[]

    def inspect(self):
        reading=super().inspect()
        if reading is None:
            return None
        at,job=reading
        a,e=self.driver.act(at.t,at.x,at.base,self.trace)
        if e is not None:
            self.edits.append(e)
        return replace(at,action=a),job


def execute(arena,events,r,p,role):
    sim=Episode(arena.specs[r],p)
    result=dict(kind="run",role=role,case=r,**asdict(sim.finish()),edits=sim.edits)
    events.append(result)
    return result


def reconstruct(initial,suffix,archive,old):
    _,entry=archive_memory(archive,{},OLD308)
    follow=[]
    current=initial
    token="inherited"
    for e in old["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            assert token==e["current"]
        elif k in ("entry_answer","follow_answer"):
            q=e["evidence"]
            item=Evidence(q["root"],q["prior"],q["goal"],q["tried"],tuple(q["state"]),
                          tuple(q["response"]),q["value"])
            (entry if k=="entry_answer" else follow).append(item)
        elif k=="drafts":
            assert (e["entry"],e["follow"])==(fingerprint(entry),fingerprint(follow))
            drafts=follow_drafts(current,suffix,entry,follow,OLD308,old["seed"],w)
            assert {k:p.token for k,p in drafts.items()}==e["tokens"]
        elif k=="adopt":
            pick=e["decision"]["role"]
            if pick!="current":
                current=drafts[pick]
                token=current.token
            assert token==e["chosen"]
    assert token==old["final"]
    for role,actor in (("held_installed",current),("held_feedback",drafts["feedback"])):
        raw=next(e for e in reversed(old["events"]) if e.get("role")==role)
        trace=rr(raw).trace
        pilot=Driver(actor)
        assert all(pilot.act(j,z.at.x,z.at.base,trace[:j])[0]==z.at.action for j,z in enumerate(trace))
    return current,drafts["feedback"],token


def offers(raw,ordinary):
    if raw["result"]==3:
        return ()
    rows=[]
    for e in raw["edits"]:
        if e.get("kind")!="follow":
            continue
        t=e["tick"]
        x=raw["trace"][t]["at"]["x"]
        open_goal=x[-1]&~raw["result"]
        if not open_goal:
            continue
        elapsed=[]
        for g,signal in ((1,"missed"),(2,"damaged")):
            if open_goal&g:
                elapsed.append(next((v["at"]["t"]-t for v in raw["trace"][t:] if v[signal]),
                                    len(raw["trace"])-t))
        rows.append(dict(root=raw["case"],tick=t,proposal=e["action"],ordinary=e["prior"],
                         goal=e["goal"],endangered=open_goal,delay=min(elapsed),
                         failed_relative_to_installed=bool(ordinary["result"]&~raw["result"]),
                         view=view(e)))
    return tuple(rows)


def choose(pool,beliefs):
    best=None
    for rows in pool.values():
        for q in rows:
            b,g,v=q["proposal"],q["goal"],q["view"]
            left,right=(d.options(v,b,g,q["root"]) for d in beliefs)
            p0={r[0]:r[1] for r in left}; p1={r[0]:r[1] for r in right}
            shift=max((abs(p0[k]-p1[k]) for k in p0.keys()&p1.keys()),default=0.)
            scope=len(beliefs[0].cells.get((b,g,q["ordinary"]),()))
            key=q["failed_relative_to_installed"],shift,-scope,-q["delay"]
            if best is None or key>best[0]:
                best=key,q
    return best[1]


def experiments(arena,events,proposal,suffix,pool,own_base,mem,c):
    for _ in range(min(c["questions"],len(pool))):
        beliefs=[Credit(v,c["neighbors"]) for v in mem]
        q=choose(pool,beliefs)
        r,t,b,g=(q[k] for k in ("root","tick","proposal","goal"))
        pool.pop(r)
        events.append(dict(kind="question",question=q))
        base=own_base[r]
        acts={}
        result={}
        for label,is_own,book in (("own",True,mem[0]),("ordinary",False,mem[1])):
            rows={}
            for a in ACTIONS:
                row=base if is_own and a==b else execute(arena,events,r,Probe(proposal,suffix,t,a,is_own),
                                                           "trial_"+label)
                assert base["trace"][:t]==row["trace"][:t] and row["trace"][t]["at"]["action"]==a
                rows[a]=row
            use=[Contrast(r,g,b,a,q["view"],rows[b]["result"],rows[a]["result"]) for a in ACTIONS if a!=b]
            book.extend(use)
            acts[label]=tuple(row["result"] for row in rows.values())
            result[label]=tuple(map(asdict,use))
        events.append(dict(kind="answer",root=r,acting=acts,contrasts=result))


def batch(arena,events,roles,where,prefix):
    profiles={k:[] for k in roles}
    steps=Counter()
    for r in where:
        for name,p in roles.items():
            row=execute(arena,events,r,p,prefix+name)
            profiles[name].append(row["result"])
            steps[name]+=len(row["trace"])
    return {k:tuple(v) for k,v in profiles.items()},dict(steps)


def study(arena,initial,base,suffix,initial_id,c,seed):
    current=initial
    current_id=initial_id
    proposal=base
    proposal_id=base.token
    mem=([],[])
    events=[]
    for w,phase in enumerate(c["worlds"]):
        arena.set_world(phase)
        events.append(dict(kind="cycle",wave=w,world=phase,current=current_id,proposal=proposal_id))
        refs={}
        pool={}
        for r in roots(arena,2320000+w*1000,c["zones"],c["ordinary_each"]):
            baseline=execute(arena,events,r,current,"ordinary")
            refs[r]=baseline if current is proposal else execute(arena,events,r,proposal,"proposal_practice")
            questions=offers(refs[r],baseline)
            if questions:
                pool[r]=questions
        experiments(arena,events,proposal,suffix,pool,refs,mem,c)
        learners={n:Credit(v,c["neighbors"]) for n,v in zip(("own","ordinary"),mem)}
        drafts={n:Revised(proposal,v,f"{seed}:{w}:{n}") for n,v in learners.items()}
        roles={"current":current,"proposal":proposal,**drafts}
        names={"current":current_id,"proposal":proposal_id,**{n:p.token for n,p in drafts.items()}}
        events.append(dict(kind="drafts",tokens=names,models={n:v.describe() for n,v in learners.items()}))
        panel=roots(arena,2420000+w*1000,c["zones"],c["panel_each"])
        profiles,steps=batch(arena,events,roles,panel,"panel_")
        order=["own","ordinary"]
        Random(seed+w).shuffle(order)
        picked=select(profiles,steps,("proposal",*order,"current"))
        k=picked["role"]
        current,current_id=roles[k],names[k]
        events.append(dict(kind="adopt",decision=picked,chosen=current_id))
        held={"inherited":initial,"installed":current,"proposal":proposal,**drafts}
        batch(arena,events,held,roots(arena,2520000+w*1000,c["zones"],c["held_each"]),"held_")
        if k in drafts:
            proposal,proposal_id=current,current_id
            # Other tails remain real history but are not new-target labels.
            mem=([],[])
    counts=Counter()
    for row in events:
        if row["kind"]=="run":
            counts.update({"episodes":1,"steps":len(row["trace"]),row["role"]:1})
    return dict(events=events,worlds=arena.archive(),counts=counts,final=current_id)


def life(job):
    i,s,source,meta,donor=job
    z=read(V306/"run1/data"/f"{OLD['seed_start']+i}.json.gz")
    inherited,_=inherit(z,source,meta,donor)
    suffix=restore(source,meta,OLD,donor)[1].backbone
    v307=read(V307/"run2/data"/f"{OLD307['seed_start']+i}.json.gz")
    v308=read(V308/"run1/data"/f"{OLD308['seed_start']+i}.json.gz")
    assert v308["source_seed"]==v307["seed"] and v307["previous_seed"]==z["seed"]
    starting=decode(inherited,suffix,v307["final"]["scope"])
    current,base,initial_id=reconstruct(starting,suffix,v307,v308)
    result=study(ChangingArena(s),current,base,suffix,initial_id,C,s)
    result.update(seed=s,index=i,source_seed=v308["seed"])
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
        for f in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V308/f).read_bytes())["code"]==0
        p=json.loads((V308/"run1/start.json").read_bytes())
        src=json.loads((V306/"run1/start.json").read_bytes())
        choices=json.loads((V301/"run1/start.json").read_bytes())["prior"]
        rows=src["prior"][:C["life_count"]]
        assert len(rows)==len(p["seeds"])==C["life_count"]
        donors={k:donor_book(choices,k) for k in {x["ancestor"] for x in rows}}
        files=[*(V308/f for f in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V308/"run1/data"/f"{OLD308['seed_start']+i}.json.gz" for i in range(len(rows))),
               *(HERE/f for f in ("run_309.py","test_309.py","contract.json","MODEL.md")),
               REPO/"src/rfl_policy_context/__init__.py"]
        pins={f:digest(REPO/f) for f in p["inputs"]}
        assert pins==p["inputs"]
        pins.update((str(f.relative_to(REPO)),digest(f)) for f in files)
        jobs=[(i,C["seed_start"]+i,src["sources"][r["source"]],r,donors[r["ancestor"]]) for i,r in enumerate(rows)]
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(r[:2]) for r in jobs]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as ex:
            for j,r in zip(jobs,ex.map(life,jobs),strict=True):
                print(j[1],r["episodes"],r["steps"],flush=True)
                totals.update(r)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/f)==h for f,h in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,elapsed=time.perf_counter()-began,
                                   parameter_updates=0,pins=len(pins)))


if __name__=="__main__":
    main()
