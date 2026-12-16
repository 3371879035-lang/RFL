"""Learn to select a whole controller at the first real common-prefix disagreement."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V310=HERE.parent/"reopen_feedback_v310"
sys.path.insert(0,str(V310))
from run_310 import (C as OLD310,OLD309,OLD308,OLD307,OLD,V309,V308,V307,V306,V301,
                     ChangingArena,Identity,Runtime,Reopen,Revised,Contrast,Credit,EntryCredit,
                     decode,digest,donor_book,empty_memory,inherit,normalize,read,
                     reconstruct,recover_309,restore,roots,rr,select,write)
from arena import Session
from rfl_whole_program_choice_v311 import Case,Choice,frame,questions,training

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


class Portfolio:
    def __init__(self,programs,choice):
        self.programs=tuple(Runtime(p) for p in programs)
        self.choice=choice
        self.picked=None
        self.fork=None

    def act(self,t,x,base,prefix):
        if self.picked is not None:
            return self.programs[self.picked].act(t,x,base,prefix)
        proposed=tuple(m.act(t,x,base,prefix) for m in self.programs)
        a=tuple(v for v,_ in proposed)
        if len(set(a))==1:
            # Keep separate controller states, but execute the shared physical action once.
            return proposed[0]
        v=frame(x,prefix,a)
        m=self.choice.read(v)
        self.picked=m
        self.fork=dict(tick=t,view=v,actions=a,member=m)
        return proposed[m]


class Episode(Session):
    def __init__(self,spec,programs,choice):
        super().__init__(spec,Identity(),None)
        self.driver=Portfolio(programs,choice)

    def inspect(self):
        reading=super().inspect()
        if reading is None:
            return None
        at,job=reading
        a,_=self.driver.act(at.t,at.x,at.base,self.trace)
        return replace(at,action=a),job


def execute(arena,events,r,programs,choice,role):
    sim=Episode(arena.specs[r],programs,choice)
    out=asdict(sim.finish())
    row=dict(kind="run",role=role,case=r,fork=sim.driver.fork,**out)
    events.append(row)
    return row


def known(records):
    """A fact exists only where both/all complete physical trails really separate."""
    trails=[q["trace"] for q in records]
    for t,steps in enumerate(zip(*trails)):
        selected=tuple(s["at"]["action"] for s in steps)
        if len(set(selected))>1:
            assert all(v["at"]["x"]==steps[0]["at"]["x"] for v in steps)
            assert all(u[:t]==trails[0][:t] for u in trails)
            trace=rr(records[0]).trace
            return Case(records[0]["case"],frame(trace[t].at.x,trace[:t],selected),
                        tuple(q["result"] for q in records))
    assert all(u==trails[0] for u in trails)
    return None


def truth(rows):
    return [Contrast(v["root"],v["goal"],v["proposal"],v["tried"],tuple(v["view"]),
                     v["reference"],v["outcome"]) for v in rows]


def portfolio_310(current,proposal,tag,archive):
    name=proposal.token
    memory=empty_memory()
    for e in archive["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            assert (e["current"],e["proposal"])==(tag,name)
            panels=defaultdict(list)
        elif k=="late_answer":
            memory["late"].extend(truth(e["rows"]))
        elif k=="early_answer":
            for l in e["lanes"]:
                memory[l].extend(truth(e["rows"]))
        elif k=="models":
            drafts={}
            for l in memory:
                typ=Credit if l=="late" else EntryCredit
                credit=typ(memory[l],OLD310["neighbors"])
                assert credit.describe()==e["readouts"][l]
                drafts[l]=(Revised if l=="late" else Reopen)(proposal,credit,e["choices"][l])
                assert drafts[l].token==e["choices"][l]
        elif k=="run" and e["role"].startswith("panel_"):
            panels[e["role"][6:]].append(e)
        elif k=="adopt":
            pick=e["decision"]["role"]
            if pick=="proposal":
                current,tag=proposal,name
            elif pick in drafts:
                current=proposal=drafts[pick]
                tag=name=current.token
                memory=empty_memory()
            assert tag==e["chosen"]
    assert tag==archive["final"]
    held=next(e for e in reversed(archive["events"]) if e.get("role")=="held_installed")
    p=Runtime(current)
    trace=rr(held).trace
    assert all(p.act(t,v.at.x,v.at.base,trace[:t])[0]==v.at.action for t,v in enumerate(trace))
    roles=[pick]
    labels=["inherited"]
    programs=[current]
    for role in ("planned","adaptive"):
        p=drafts[role]
        if all(p is not q for q in programs):
            roles.append(role)
            labels.append(role)
            programs.append(p)
    archived=tuple(f for q in zip(*(panels[r] for r in roles),strict=True) if (f:=known(q)) is not None)
    return tuple(programs),tuple(labels),tuple(roles),archived


def practice(arena,events,where,ordinary,programs,mem):
    for r in where:
        actual=ordinary[r]
        f=actual["fork"]
        paid=[]
        for j in range(len(programs)):
            row=actual if j==f["member"] else execute(arena,events,r,programs,Choice(j),"trial")
            assert all(row["fork"][k]==f[k] for k in ("tick","view","actions"))
            assert row["fork"]["member"]==j and row["trace"][:f["tick"]]==actual["trace"][:f["tick"]]
            paid.append(row)
        record=known(paid)
        assert record and record.frame==f["view"]
        events.append(dict(kind="answer",case=r,fact=asdict(record),reused=f["member"]))
        mem.append(record)


def batch(arena,events,programs,roles,bank,tag):
    scores={k:[] for k in roles}
    cost=Counter()
    for r in bank:
        for k,controller in roles.items():
            p=execute(arena,events,r,programs,controller,tag+k)
            scores[k].append(p["result"])
            cost[k]+=len(p["trace"])
    return {k:tuple(v) for k,v in scores.items()},dict(cost)


def study(arena,programs,labels,source_roles,archive,c,seed):
    current=Choice(0)
    token="inherited"
    mem=list(archive)
    events=[]
    for w,phase in enumerate(c["worlds"]):
        arena.set_world(phase)
        events.append(dict(kind="cycle",wave=w,world=phase,current=token))
        ordinary={}
        for r in roots(arena,2920000+1000*w,c["zones"],c["ordinary_each"]):
            ordinary[r]=execute(arena,events,r,programs,current,"ordinary")
        prior=training(mem)
        where=questions(ordinary,mem,*prior[:2],c["question_roots"],seed+w)
        events.append(dict(kind="questions",roots=where,consensus=asdict(prior[0]),local=asdict(prior[1])))
        practice(arena,events,where,ordinary,programs,mem)
        f,g,loo=training(mem)
        controls={"current":current,"fixed":f,"context":g}
        tags={"current":token,"fixed":f"{seed}:{w}:fixed","context":f"{seed}:{w}:context"}
        events.append(dict(kind="models",models={n:asdict(v) for n,v in controls.items()},
                           tokens=tags,loo=loo,roots=len(mem)))
        results,steps=batch(arena,events,programs,controls,
                            roots(arena,3020000+1000*w,c["zones"],c["panel_each"]),"panel_")
        # Same goal profiles and cost should not promote an otherwise identical rule.
        order=("fixed","context","current")
        picked=select(results,steps,order)
        k=picked["role"]
        token,current=tags[k],controls[k]
        events.append(dict(kind="adopt",decision=picked,chosen=token))
        held={**{f"member_{i}":Choice(i) for i in range(len(programs))},
              "installed":current,"fixed":f,"context":g}
        batch(arena,events,programs,held,roots(arena,3120000+1000*w,c["zones"],c["held_each"]),"held_")
    count=Counter()
    for e in events:
        if e["kind"]=="run":
            count.update({"episodes":1,"steps":len(e["trace"]),e["role"]:1})
    return dict(menu=labels,original_roles=source_roles,archive=tuple(map(asdict,archive)),
                events=events,worlds=arena.archive(),counts=count,final=token)


def life(job):
    i,s,source,meta,donor=job
    a=read(V306/"run1/data"/f"{OLD['seed_start']+i}.json.gz")
    b=read(V307/"run2/data"/f"{OLD307['seed_start']+i}.json.gz")
    c=read(V308/"run1/data"/f"{OLD308['seed_start']+i}.json.gz")
    d=read(V309/"run1/data"/f"{OLD309['seed_start']+i}.json.gz")
    e=read(V310/"run1/data"/f"{OLD310['seed_start']+i}.json.gz")
    assert e["source_seed"]==d["seed"] and d["source_seed"]==c["seed"] and c["source_seed"]==b["seed"]
    assert b["previous_seed"]==a["seed"]
    prior,_=inherit(a,source,meta,donor)
    suffix=restore(source,meta,OLD,donor)[1].backbone
    p=decode(prior,suffix,b["final"]["scope"])
    recovered=portfolio_310(*recover_309(*reconstruct(p,suffix,b,c),d),e)
    result=study(ChangingArena(s),*recovered,C,s)
    result.update(seed=s,index=i,source_seed=e["seed"])
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(result,f,separators=(",",":"),allow_nan=False)
    return result["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    started=time.perf_counter()
    status=1
    pins={}
    totals=Counter()
    try:
        for p in ("run1/exit.json","review_launch2/exit.json"):
            assert json.loads((V310/p).read_bytes())["code"]==0
        old=json.loads((V310/"run1/start.json").read_bytes())
        meta=json.loads((V306/"run1/start.json").read_bytes())
        catalog=json.loads((V301/"run1/start.json").read_bytes())["prior"]
        rows=meta["prior"][:C["life_count"]]
        assert len(rows)==len(old["seeds"])==C["life_count"]
        donors={a:donor_book(catalog,a) for a in {r["ancestor"] for r in rows}}
        pins={p:digest(REPO/p) for p in old["inputs"]}
        assert pins==old["inputs"]
        extra=[*(V310/p for p in ("run1/start.json","run1/exit.json","review_launch2/exit.json")),
               *(V310/"run1/data"/f"{OLD310['seed_start']+i}.json.gz" for i in range(len(rows))),
               *(HERE/p for p in ("run_311.py","test_311.py","contract.json","MODEL.md")),
               REPO/"src/rfl_whole_program_choice_v311/__init__.py"]
        pins.update((str(f.relative_to(REPO)),digest(f)) for f in extra)
        jobs=[(i,C["seed_start"]+i,meta["sources"][r["source"]],r,donors[r["ancestor"]]) for i,r in enumerate(rows)]
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(j[:2]) for j in jobs]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,s in zip(jobs,pool.map(life,jobs),strict=True):
                print(j[1],s["episodes"],s["steps"],flush=True)
                totals.update(s)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/f)==v for f,v in pins.items())
        status=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=status,totals=totals,elapsed=time.perf_counter()-started,
                                   parameter_updates=0,pins=len(pins)))


if __name__=="__main__":
    main()
