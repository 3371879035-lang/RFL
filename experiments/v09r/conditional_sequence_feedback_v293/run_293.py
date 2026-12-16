"""Learn conditions for previously practiced compositions, and execute them whole."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V292 = HERE.parent/"feedback_suffix_hypotheses_v292"
sys.path[:0] = [str(REPO/"src"), str(V292)]
from run_292 import StudyArena, emit, write, digest, inputs as old_paths
from rfl_applicability import Applicable, Memory, Trial
from rfl_decisions import Edit, Policy
from rfl_practice import Boundary
from rfl_retention import select
from rfl_sequences import Move, Program

C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"


def wire(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


def source_recipes(c):
    run = V292/"run1"
    exit = json.loads((run/"exit.json").read_bytes())
    assert exit["code"]==0 and exit["unchanged"]
    assert json.loads((V292/"audit_launch1/exit.json").read_bytes())["code"]==0
    files = [run/"exit.json",V292/"audit_launch1/exit.json"]
    recipes = {}
    for seed in exit["enrolled"]:
        path = run/"data"/f"{seed}.json.gz"
        files.append(path)
        with gzip.open(path,"rt",encoding="utf8") as f:
            z = json.load(f)
        for e in z["events"]:
            if e["kind"]!="whole_candidates":
                continue
            for role,p in e["programs"].items():
                if len(p.get("moves",()))!=2:
                    continue
                tested = [r["case"] for r in z["events"] if r["kind"]=="run"
                          and r["arm"]==e["arm"] and r["role"]=="whole_"+role]
                assert len(set(tested))==8
                w = recipes.setdefault(wire(p),dict(program=p,occurrences=[]))
                w["occurrences"].append(dict(seed=seed, arm=e["arm"],role=role,
                    preceding_practice=[r[0] for r in e["sources"][role] if r[-1]],whole_roots=tested))
                assert w["occurrences"][-1]["preceding_practice"]
    assert len(recipes)==c["expected_recipes"]
    return list(recipes.values()), files


def compile_recipe(shape):
    def edit(e):
        b = e["cut"]
        return Edit(e["at"],e["prior"],e["replacement"],Boundary(**b) if b else None,e["side"],e["merit"])
    anchor = Policy(tuple(tuple(edit(e) for e in layer) for layer in shape["anchor"]["layers"]))
    return Program(anchor,tuple(Move(**x) for x in shape["moves"]))


def describe(a):
    if isinstance(a, Applicable):
        v = sha256(wire([asdict(x) for x in a.memory.trials]).encode()).hexdigest()
        return dict(kind=a.mode,basis=v,generation=a.generation,observations=len(a.memory.trials),
                    reached=len(a.memory.later),moves=[asdict(m) for m in a.moves])
    return dict(kind="fixed",moves=[asdict(m) for m in a.moves] if isinstance(a,Program) else [])


def finish(events, root, role, arm, stage, session):
    emit(events,role,root,session.finish())
    row = events[-1]
    row.update(arm=arm,stage=stage)
    return row


def gather(arena, events, joint, head, stage, c):
    early, late = joint.moves
    new = []
    for i,region in enumerate(c["training_zones"][stage]):
        used = 0
        roots = arena.allocate(1000*stage+i*100,c["ordinary_per_zone"],region)
        for root in roots:
            route = arena.session(root,joint.anchor)
            paid,frame = route.pause(early.tick)
            take = frame is not None and frame.action==early.before and used<c["probe_per_zone"]
            events.append(dict(kind="front",case=root,stage=stage,paid=paid,at=asdict(frame) if frame else None,ask=take))
            base = finish(events,root,"study_C","shared",stage,route)
            if not take:
                continue
            used += 1
            h = finish(events,root,"study_H","shared",stage,arena.session(root,head))
            j = finish(events,root,"study_J","shared",stage,arena.session(root,joint))
            assert h["trace"][:early.tick]==j["trace"][:early.tick]==base["trace"][:early.tick]
            assert all(x["trace"][early.tick]["at"]["x"]==frame.x for x in (base,h,j))
            reached = late.tick<len(h["trace"]) and h["trace"][late.tick]["at"]["action"]==late.before
            if reached:
                assert h["trace"][:late.tick]==j["trace"][:late.tick]
                a,b = (x["trace"][late.tick]["at"] for x in (h,j))
                assert a["x"]==b["x"] and b["action"]==late.after!=a["action"]
                x = tuple(a["x"])
            else:
                assert h["trace"]==j["trace"] and h["result"]==j["result"]
                x = None
            t = Trial(root,tuple(frame.x),x,base["result"],h["result"],j["result"])
            new.append(t)
            events.append(dict(kind="feedback",stage=stage,case=root,trial=asdict(t)))
    return new


def reserve(arena, offset, c, each):
    return tuple(r for i,z in enumerate(c["panel_zones"]) for r in arena.allocate(offset+100*i,each,z))


def whole(arena, events, active, constants, proposal, arm, stage, panel, seed):
    pool = {"current":active}
    for name,p in (*constants.items(),("hypothesis",proposal)):
        if p not in pool.values():
            pool[name] = p
    events.append(dict(kind="proposals",arm=arm,stage=stage,candidates={n:describe(x) for n,x in pool.items()}))
    profiles,costs = {n:[] for n in pool},{n:0 for n in pool}
    for r in panel:
        for n,actor in pool.items():
            x = finish(events,r,"whole_"+n,arm,stage,arena.session(r,actor))
            profiles[n].append(x["result"])
            costs[n] += len(x["trace"])
    order = list(pool)
    Random(seed*65537+stage).shuffle(order)
    q = select({n:tuple(v) for n,v in profiles.items()},costs,tuple(order))
    events.append(dict(kind="choice",arm=arm,stage=stage,decision=q))
    return pool[q["role"]]


def tally(events):
    counts = Counter()
    for r in events:
        if r["kind"]=="run":
            counts["executions"] += 1
            counts["steps"] += len(r["trace"])
            counts[r["arm"]+":"+r["role"]] += 1
    return counts


def study(arena, seed, identity, shape, c):
    joint = compile_recipe(shape)
    head = Program(joint.anchor,joint.moves[:1])
    tail = Program(joint.anchor,joint.moves[1:])
    constants = dict(anchor=joint.anchor,head=head,tail=tail,joint=joint)
    assert list(constants)==c["roles"]
    events, trials = [], []
    arms = c["arms"]
    active = dict.fromkeys(arms,joint.anchor)
    for s,_ in enumerate(c["training_zones"]):
        trials.extend(gather(arena,events,joint,head,s,c))
        mem = Memory.from_trials(trials,c["neighbors"])
        models = {a:Applicable(joint.anchor,head.moves if a=="context_single" else joint.moves,a,mem,s)
                  for a in arms}
        events.append(dict(kind="memory",stage=s,definitions={a:describe(x) for a,x in models.items()},
                           changes=mem.revisions))
        panel = reserve(arena,10000+s*1000,c,c["whole_each"])
        ordinary = reserve(arena,20000+s*1000,c,c["ordinary_after_each"])
        for a in arms:
            live = whole(arena,events,active[a],constants,models[a],a,s,panel,seed)
            active[a] = live
            for root in ordinary:
                finish(events,root,"ordinary_after",a,s,arena.session(root,live))

    for root in reserve(arena,30000,c,c["held_each"]):
        for n in ("anchor","head","joint"):
            finish(events,root,"held_"+n,"shared",2,arena.session(root,constants[n]))
        for a in arms:
            finish(events,root,"held_frozen_proposal",a,2,arena.session(root,models[a]))
            finish(events,root,"held_live",a,2,arena.session(root,active[a]))
    return dict(seed=seed,recipe=identity,events=events,final={a:describe(x) for a,x in active.items()},
                totals=tally(events))


def life(task):
    identity, seed, shape = task
    arena = StudyArena(seed)
    report = study(arena,seed,identity,shape,C)
    report["worlds"] = arena.archive()
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(report,f,separators=(",",":"),allow_nan=False)
    return report["totals"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    catalog, source = source_recipes(C)
    paths = [HERE/n for n in ("MODEL.md","contract.json","run_293.py","test_293.py")]
    paths += source+[REPO/"src/rfl_applicability/__init__.py"]
    pins = old_paths() | {str(x.relative_to(REPO)):digest(x) for x in paths}
    tasks = [(i,C["seed_start"]+i*C["repeats"]+j,q["program"])
             for i,q in enumerate(catalog) for j in range(C["repeats"])]
    write(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),contract=C,
                                recipes=catalog,inputs=pins))
    t,code = time.perf_counter(),1
    sums = Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,s,_),counts in zip(tasks,pool.map(life,tasks),strict=True):
                sums.update(counts)
                print(s,counts["executions"],counts["steps"],flush=True)
        assert sums["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=sums,elapsed=time.perf_counter()-t,
              unchanged=all(digest(REPO/p)==h for p,h in pins.items()),parameter_updates=0,
              utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
