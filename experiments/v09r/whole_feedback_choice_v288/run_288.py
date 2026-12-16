"""Same executed question pipeline; two ways to act on its whole-policy feedback."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V287=HERE.parent/"direction_of_feedback_v287"
sys.path[:0]=[str(REPO/"src"),str(V287)]
from run_287 import run_block,write,emit,Arena,Policy,Ledger,digest,V286,V284,PREV
from rfl_whole_choice import PanelTap,decide,ROLES

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


def learn(arena,roots,panel,current,memory,arm,seed,i,limits):
    priority=list(ROLES)
    Random(seed*131071+i).shuffle(priority)
    observation=PanelTap(arena,panel)
    feedback,proposal=run_block(observation,roots,panel,current,memory,limits["intake"],
                                Random(seed*65537+i),limits)
    actors,profiles,costs=observation.complete()
    assert actors["current"] is current
    assert "proposed" not in actors or actors["proposed"] is proposal
    choice=decide(profiles,costs,tuple(priority),arm=="practice_choice")
    assert feedback["kept"]==("proposed" in choice["admissible"])
    return dict(feedback=feedback,choice=choice),actors[choice["role"]]


def life(seed):
    arena=Arena(seed)
    arms=C["arms"]
    live={a:Policy() for a in arms}
    memory={a:{} for a in arms}
    totals={a:Counter() for a in arms}
    history,held=[],{}

    def tally(a,journal):
        for e in journal:
            if e["kind"]=="run":
                totals[a][e["role"]]+=1
                totals[a]["executions"]+=1
                totals[a]["steps"]+=len(e["trace"])

    def hold(i):
        rows={}
        for j,name in enumerate(C["held_regions"]):
            cases=arena.allocate(100000+i*1000+j*100,C["held_each"],name)
            rows[name]={}
            for a in arms:
                entries=[]
                for id in cases:
                    emit(entries,"held",id,arena.session(id,live[a]).finish())
                tally(a,entries)
                rows[name][a]=entries
        held[i]=rows

    hold(0)
    n=C["discovery_ordinary"]+C["ordinary_per_batch"]*C["batches"]
    for i,z in enumerate(C["regions"]):
        roots=arena.allocate(1000*i,n,z)
        panel=arena.allocate(1000*i+100,C["panel"],z)
        rows={}
        for a in arms:
            current=live[a]
            if current not in memory[a]:
                memory[a][current]=Ledger(True)
            evidence,p=learn(arena,roots,panel,current,memory[a][current],a,seed,i,C)
            tally(a,evidence["feedback"]["events"])
            totals[a]["selected_"+evidence["choice"]["role"]]+=1
            live[a]=p
            rows[a]=evidence
        history.append(dict(region=z,arms=rows))
        if i+1 in C["held_rounds"]:
            hold(i+1)
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(dict(seed=seed,worlds=arena.archive(),history=history,held=held,totals=totals,
                           final={a:asdict(p) for a,p in live.items()}),f,separators=(",",":"),allow_nan=False)
    return totals


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    paths=[HERE/n for n in ("MODEL.md","contract.json","run_288.py","test_288.py")]
    paths += [V287/n for n in ("run_287.py","contract.json")]
    paths += [V286/n for n in ("run_286.py","contract.json","arena.py")]
    paths += [V284/"dispatch.py",PREV/"port.py"]
    paths += [REPO/"src"/p for p in ("rfl_whole_choice/__init__.py","rfl_directional/__init__.py",
              "rfl_hypotheses/__init__.py","rfl_decisions/__init__.py","rfl_practice/__init__.py","rfl_practice/loop.py")]
    pins={str(p.relative_to(REPO)):digest(p) for p in paths}
    started,ok=time.perf_counter(),1
    write(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),contract=C,inputs=pins))
    sums={a:Counter() for a in C["arms"]}
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed,totals in zip(C["seeds"],pool.map(life,C["seeds"])):
                for a,q in totals.items():
                    sums[a].update(q)
                print(seed,[(x["steps"],x["selected_ungated"]) for x in totals.values()],flush=True)
        assert sum(q["steps"] for q in sums.values())<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        ok=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=ok,totals=sums,parameter_updates=0,
                                  utc=datetime.now(timezone.utc).isoformat(),elapsed=time.perf_counter()-started,
                                  unchanged=all(digest(REPO/p)==h for p,h in pins.items())))


if __name__=="__main__":
    main()
