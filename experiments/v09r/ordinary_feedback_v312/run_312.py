"""Let natural ordinary outcomes teach a whole-program chooser without extra diagnosis."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V311=HERE.parent/"whole_program_choice_v311"
sys.path.insert(0,str(V311))
from run_311 import (C as OLD311,OLD310,OLD309,OLD308,OLD307,OLD,V310,V309,V308,V307,V306,V301,
                     ChangingArena,Portfolio,Choice,batch,decode,digest,donor_book,execute,inherit,
                     normalize,portfolio_310,practice,read,reconstruct,recover_309,restore,roots,
                     rr,select,write,questions)
from rfl_fact_policy_choice_v312 import Fact,MODES,atomic,enter,readouts

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def read_fact(v):
    return Fact(v["root"],tuple(v["frame"]),tuple(v["outcomes"]))


def recover(actual,programs):
    n=len(programs)
    ledger={r["root"]:read_fact(r) for r in actual["archive"]}
    token="inherited"
    current=Choice(0)
    for e in actual["events"]:
        k=e["kind"]
        if k=="cycle":
            assert token==e["current"]
        elif k=="run" and e["role"]=="ordinary":
            v=atomic(e,n)
            if v:
                enter(ledger,v)
        elif k=="answer":
            enter(ledger,read_fact(e["fact"]))
        elif k=="models":
            names=e["tokens"]
            models={k:Choice(**p) for k,p in e["models"].items()}
            assert current==models["current"]
        elif k=="adopt":
            role=e["decision"]["role"]
            current,token=models[role],names[role]
            assert token==e["chosen"]
    assert token==actual["final"]
    old=next(r for r in reversed(actual["events"]) if r.get("role")=="held_installed")
    trace=rr(old).trace
    chooser=Portfolio(programs,current)
    assert all(chooser.act(j,v.at.x,v.at.base,trace[:j])[0]==v.at.action for j,v in enumerate(trace))
    assert normalize(chooser.fork)==old["fork"]
    return current,token,ledger


def study(arena,programs,menu,origin,prior,current,token,ledger,c,seed):
    events=[]
    n=len(programs)
    warm=tuple(map(asdict,ledger.values()))
    initial=token
    for w,phase in enumerate(c["worlds"]):
        arena.set_world(phase)
        events.append(dict(kind="cycle",wave=w,world=phase,current=token))
        ordinary={}
        for r in roots(arena,3220000+1000*w,c["zones"],c["ordinary_each"]):
            raw=ordinary[r]=execute(arena,events,r,programs,current,"ordinary")
            v=atomic(raw,n)
            if v:
                enter(ledger,v)
        choices,info=readouts(ledger,n,c,("pairs","all"))
        paired=tuple(v for v in ledger.values() if v.complete)
        where=questions(ordinary,paired,choices["pairs"],choices["all"],c["question_roots"],seed+w)
        events.append(dict(kind="questions",cases=where,choices={k:asdict(v) for k,v in choices.items()},info=info))
        got=[]
        practice(arena,events,where,ordinary,programs,got)
        for x in got:
            enter(ledger,Fact(x.root,x.frame,x.outcomes))
        new,info=readouts(ledger,n,c)
        models={"current":current,**new}
        names={"current":token,**{k:f"{seed}:{w}:{k}" for k in MODES}}
        events.append(dict(kind="models",tokens=names,choices={k:asdict(v) for k,v in models.items()},info=info))
        scores,paid=batch(arena,events,programs,models,
                          roots(arena,3320000+1000*w,c["zones"],c["panel_each"]),"panel_")
        verdict=select(scores,paid,("pairs","no_success","all","current"))
        role=verdict["role"]
        current,token=models[role],names[role]
        events.append(dict(kind="adopt",decision=verdict,chosen=token))
        held={**{f"member_{i}":Choice(i) for i in range(n)},"installed":current,**new}
        batch(arena,events,programs,held,roots(arena,3420000+1000*w,c["zones"],c["held_each"]),"held_")
    totals=Counter()
    for e in events:
        if e["kind"]=="run":
            totals.update({"episodes":1,"steps":len(e["trace"]),e["role"]:1})
    return dict(events=events,worlds=arena.archive(),counts=totals,final=token,
                menu=menu,source_roles=origin,warm=warm,initial=initial,
                original_v310_pairs=prior)


def life(job):
    i,s,source,meta,donor=job
    a=read(V306/"run1/data"/f"{OLD['seed_start']+i}.json.gz")
    b=read(V307/"run2/data"/f"{OLD307['seed_start']+i}.json.gz")
    c=read(V308/"run1/data"/f"{OLD308['seed_start']+i}.json.gz")
    d=read(V309/"run1/data"/f"{OLD309['seed_start']+i}.json.gz")
    e=read(V310/"run1/data"/f"{OLD310['seed_start']+i}.json.gz")
    f=read(V311/"run1/data"/f"{OLD311['seed_start']+i}.json.gz")
    assert f["source_seed"]==e["seed"] and e["source_seed"]==d["seed"] and d["source_seed"]==c["seed"]
    assert c["source_seed"]==b["seed"] and b["previous_seed"]==a["seed"]
    original,_=inherit(a,source,meta,donor)
    suffix=restore(source,meta,OLD,donor)[1].backbone
    p=decode(original,suffix,b["final"]["scope"])
    programs,menu,origin,archive=portfolio_310(*recover_309(*reconstruct(p,suffix,b,c),d),e)
    assert list(menu)==f["menu"] and list(origin)==f["original_roles"]
    # Portfolio identities and archived comparisons match exactly. Only actual recorded outcomes teach.
    assert normalize(list(map(asdict,archive)))==f["archive"]
    current,token,ledger=recover(f,programs)
    row=study(ChangingArena(s),programs,menu,origin,len(archive),current,token,ledger,C,s)
    row.update(seed=s,index=i,source_seed=f["seed"])
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as gz:
            json.dump(row,gz,separators=(",",":"),allow_nan=False)
    return row["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    began=time.perf_counter()
    code=1
    totals=Counter()
    pins={}
    try:
        for suffix in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V311/suffix).read_bytes())["code"]==0
        v311=json.loads((V311/"run1/start.json").read_bytes())
        m=json.loads((V306/"run1/start.json").read_bytes())
        catalog=json.loads((V301/"run1/start.json").read_bytes())["prior"]
        rows=m["prior"][:C["life_count"]]
        assert len(rows)==len(v311["seeds"])==C["life_count"]
        donors={k:donor_book(catalog,k) for k in {r["ancestor"] for r in rows}}
        pins={k:digest(REPO/k) for k in v311["inputs"]}
        assert pins==v311["inputs"]
        paths=[*(V311/p for p in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V311/"run1/data"/f"{OLD311['seed_start']+i}.json.gz" for i in range(len(rows))),
               *(HERE/p for p in ("run_312.py","test_312.py","contract.json","MODEL.md")),
               REPO/"src/rfl_fact_policy_choice_v312/__init__.py"]
        pins.update((str(f.relative_to(REPO)),digest(f)) for f in paths)
        jobs=[(i,C["seed_start"]+i,m["sources"][r["source"]],r,donors[r["ancestor"]]) for i,r in enumerate(rows)]
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(j[:2]) for j in jobs]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,counts in zip(jobs,pool.map(life,jobs),strict=True):
                print(j[1],counts["episodes"],counts["steps"],flush=True)
                totals.update(counts)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==h for k,h in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,elapsed=time.perf_counter()-began,
                                   parameter_updates=0,pins=len(pins)))


if __name__=="__main__":
    main()
