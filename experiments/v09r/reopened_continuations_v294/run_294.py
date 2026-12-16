"""Use failure of a genuinely retained conditional plan to ask a new real question."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
V293 = HERE.parent/"conditional_sequence_feedback_v293"
sys.path[:0] = [str(REPO/"src"), str(V293)]
from run_293 import StudyArena, compile_recipe, describe as original_description, digest, emit, write
from run_292 import inputs as inherited_pins
from rfl_applicability import Applicable, Memory, Trial
from rfl_reopen import Flexible, Probe, choose, context, remaining
from rfl_retention import select
from rfl_sequences import Move, Program

C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"


def historical(c):
    root = V293/"run1"
    cert = V293/"audit_launch1/exit.json"
    audited = V293/"analysis1/summary.json"
    start = root/"start.json"
    end = root/"exit.json"
    assert json.loads(cert.read_bytes())["code"] == json.loads(end.read_bytes())["code"] == 0
    summary = json.loads(audited.read_bytes())
    catalog = json.loads(start.read_bytes())["recipes"]
    sources = []
    paths = [cert,audited,start,end]
    for entry in summary["seeds"]:
        f = entry["final"]["factorized"]
        if f["kind"]!="factorized":
            continue
        seed, rid = entry["seed"], entry["recipe"]
        file = root/"data"/f"{seed}.json.gz"
        with gzip.open(file,"rt",encoding="utf8") as s:
            z = json.load(s)
        assert z["final"]["factorized"]==f and z["recipe"]==rid
        phase = f["generation"]
        generation = [e for e in z["events"] if e["kind"]=="choice" and e["arm"]=="factorized"]
        assert generation[phase]["decision"]["role"]=="hypothesis"
        assert all(x["decision"]["role"]=="current" for x in generation[phase+1:])
        facts = [e["trial"] for e in z["events"] if e["kind"]=="feedback" and e["stage"]<=phase]
        src = dict(seed=seed,recipe=rid,generation=phase,known=facts,program=catalog[rid]["program"],
                   actual_after_whole=f)
        _,a = restore(src,c["neighbors"])
        assert original_description(a)==f
        sources.append(src)
        paths.append(file)
    assert len(sources)==c["expected_histories"]
    return sources,paths


def to_fact(d):
    return Trial(d["root"],tuple(d["early"]),tuple(d["later"]) if d["later"] is not None else None,
                 d["anchor"],d["head"],d["joint"])


def restore(source,n):
    prior = tuple(map(to_fact,source["known"]))
    j = compile_recipe(source["program"])
    actor = Applicable(j.anchor,j.moves,"factorized",Memory.from_trials(prior,n),source["generation"])
    return prior,actor


def describe(a):
    if isinstance(a,Flexible):
        return dict(kind="open",known=describe(a.known),
                    practice=[(r.case,r.action,r.tried,r.supports) for r in a.notes])
    return original_description(a)


def execute(arena,events,root,actor,role,arm="shared"):
    emit(events,role,root,arena.session(root,actor).finish())
    events[-1]["arm"] = arm
    return events[-1]


def fired(anchor,move,r):
    if move.tick>=len(r["trace"]):
        return False
    v = r["trace"][move.tick]["at"]
    return v["action"]==move.after and anchor.action(v["t"],v["x"],v["base"])==move.before


def opportunity(a,run):
    move = a.moves[1]
    if len(run["trace"])<=move.tick:
        return False
    v = run["trace"][move.tick]["at"]
    return a.anchor.action(v["t"],v["x"],v["base"])==move.before


def rooted(a,c,h,j):
    t,s = a.moves[0].tick,a.moves[1].tick
    assert c["trace"][:t]==h["trace"][:t]==j["trace"][:t]
    assert fired(a.anchor,a.moves[0],h) and fired(a.anchor,a.moves[0],j)
    v = c["trace"][t]["at"]
    assert h["trace"][t]["at"]["x"]==j["trace"][t]["at"]["x"]==v["x"]
    if opportunity(a,h):
        assert h["trace"][:s]==j["trace"][:s]
        where = tuple(h["trace"][s]["at"]["x"])
        assert tuple(j["trace"][s]["at"]["x"])==where
        assert fired(a.anchor,a.moves[1],j) and not fired(a.anchor,a.moves[1],h)
    else:
        assert h["trace"]==j["trace"] and h["result"]==j["result"]
        where = None
    root = c["case"]
    assert h["case"]==j["case"]==root
    return Trial(root,tuple(v["x"]),where,c["result"],h["result"],j["result"])


def roots(arena,offset,zones,n):
    return tuple(k for i,z in enumerate(zones) for k in arena.allocate(offset+100*i,n,z))


def discover(arena,events,prior,active,seed,c):
    first,tail = active.moves
    head = Program(active.anchor,(first,))
    joint = Program(active.anchor,active.moves)
    arms = c["arms"]
    local, options, backup = [], [], []
    rng = Random(seed*32323)
    for i,z in enumerate(c["zones"]):
        bank = arena.allocate(10000+i*100,c["ordinary_each"],z)
        live = [execute(arena,events,r,active,"ordinary_reuse") for r in bank]
        feasible = [r for r in live if r["result"]!=3 and fired(active.anchor,first,r)]
        selected = rng.sample(feasible,min(c["main_queries_each"],len(feasible)))
        events.append(dict(kind="challenge_bank",zone=z,
                           actual_failures=sum(r["result"]!=3 for r in live),
                           after_head=[r["case"] for r in feasible],selected=[r["case"] for r in selected]))
        for old in selected:
            x = old["case"]
            runs = [execute(arena,events,x,p,"challenge_"+n)
                    for n,p in (("anchor",active.anchor),("head",head),("joint",joint))]
            fact = rooted(active,*runs)
            local.append(fact)
            projection = runs[2] if fired(active.anchor,tail,old) else runs[1]
            assert old["trace"]==projection["trace"] and old["result"]==projection["result"]
            g = remaining(fact.later[-1],fact.head,fact.joint) if fact.later is not None else 0
            state = ("no_tail_opportunity" if fact.later is None else "anchor_complete" if fact.anchor==3
                     else "unresolved_after_tail" if g else "no_common_live_missing_goal")
            events.append(dict(kind="comparison",case=x,trial=asdict(fact),state=state,goal=g))
            if state=="unresolved_after_tail":
                options.append((fact,g,runs[1]))

    for r in roots(arena,20000,c["zones"],c["ordinary_each"]):
        run = execute(arena,events,r,active,"ordinary_reserve")
        if run["result"]!=3 and fired(active.anchor,first,run) and opportunity(active,run):
            backup.append(run)
    rng.shuffle(options)
    rng.shuffle(backup)
    count = min(len(options),len(backup),c["extra_max"])
    events.append(dict(kind="slots",problem=[f.root for f,_,_ in options],
                       old_context=[r["case"] for r in backup],count=count))
    histories = {a:[*prior,*local] for a in arms}
    extra = {a:[] for a in arms}
    for (fact,g,h),revise in zip(options[:count],backup[:count],strict=True):
        case = revise["case"]
        anchor_record = execute(arena,events,case,active.anchor,"reserve_anchor")
        if fired(active.anchor,tail,revise):
            paired_h = execute(arena,events,case,head,"reserve_complement","scope_only")
            paired_j = revise
            method = "head"
        else:
            paired_h = revise
            paired_j = execute(arena,events,case,joint,"reserve_complement","scope_only")
            method = "joint"
        ref = rooted(active,anchor_record,paired_h,paired_j)
        histories["scope_only"].append(ref)
        events.append(dict(kind="old_feedback",case=case,other=method,trial=asdict(ref)))

        legal = tuple(a for a in range(4) if a not in (tail.before,tail.after))
        key = seed*7529+fact.root*919
        for arm in ("open_uniform","open_feedback"):
            a,no_history,note = choose(fact.later,g,legal,extra[arm],arm,key,c["neighbors"])
            events.append(dict(kind="question",case=fact.root,arm=arm,slot=len(extra[arm]),eligible=legal,
                               goal=g,state=fact.later,without_feedback=no_history,reason=note,selected=a))
            move = Move(tail.tick,tail.before,a)
            test = Program(active.anchor,(first,move))
            run = execute(arena,events,fact.root,test,"new_tail",arm)
            assert run["trace"][:tail.tick]==h["trace"][:tail.tick] and fired(active.anchor,move,run)
            assert tuple(run["trace"][tail.tick]["at"]["x"])==fact.later
            real = Probe(fact.root,fact.later,context(fact.later,g),g,a,fact.anchor,fact.head,fact.joint,run["result"])
            extra[arm].append(real)
            events.append(dict(kind="new_feedback",case=fact.root,arm=arm,supports=real.supports,proof=asdict(real)))

    proposal,gates = {},{}
    for arm in arms:
        m = Memory.from_trials(histories[arm],c["neighbors"])
        updated = Applicable(active.anchor,active.moves,"factorized",m,2)
        gates[arm] = updated
        proposal[arm] = (Applicable(active.anchor,active.moves,"direct_end",m,2) if arm=="scope_only"
                       else Flexible(active.anchor,active.moves,updated,tuple(extra[arm])))
    return gates,proposal


def decide(arena,events,arm,actors,starts,seed,phase):
    pool={}
    for name,p in actors.items():
        if p not in pool.values():
            pool[name] = p
    events.append(dict(kind="offered",phase=phase,arm=arm,actors={n:describe(p) for n,p in pool.items()}))
    profiles,steps = {k:[] for k in pool},{k:0 for k in pool}
    for root in starts:
        for name,p in pool.items():
            r = execute(arena,events,root,p,phase+"_"+name,arm)
            profiles[name].append(r["result"])
            steps[name] += len(r["trace"])
    order = list(pool)
    Random(seed*65537+len(phase)).shuffle(order)
    q = select({k:tuple(v) for k,v in profiles.items()},steps,tuple(order))
    events.append(dict(kind="selection",phase=phase,arm=arm,decision=q))
    return pool[q["role"]]


def tally(events):
    counts = Counter()
    for r in events:
        if r["kind"]=="run":
            counts["executions"] += 1
            counts["steps"] += len(r["trace"])
            counts[r["arm"]+":"+r["role"]] += 1
    return counts


def study(arena,seed,identity,source,c):
    history,active = restore(source,c["neighbors"])
    events = []
    updated,draft = discover(arena,events,history,active,seed,c)
    panel = roots(arena,30000,c["zones"],c["whole_each"])
    future = roots(arena,40000,c["zones"],c["future_each"])
    repeat = roots(arena,50000,c["zones"],c["recheck_each"])
    held = roots(arena,60000,c["zones"],c["held_each"])
    anchor = active.anchor
    fixed = dict(anchor=anchor,head=Program(anchor,active.moves[:1]),
                 tail=Program(anchor,active.moves[1:]),joint=Program(anchor,active.moves))
    everyone={}
    for arm in c["arms"]:
        saved = decide(arena,events,arm,dict(current=active,**fixed,revised=updated[arm],proposal=draft[arm]),
                       panel,seed,"whole")
        for r in future:
            execute(arena,events,r,saved,"ordinary_after",arm)
        everyone[arm] = decide(arena,events,arm,dict(current=saved,prior=active,revised=updated[arm]),
                              repeat,seed,"recheck")
    for r in held:
        execute(arena,events,r,active,"held_prior")
        for arm in c["arms"]:
            execute(arena,events,r,everyone[arm],"held",arm)
    return dict(seed=seed,history=identity,events=events,settled={a:describe(x) for a,x in everyone.items()},
                totals=tally(events))


def life(task):
    i,seed,source = task
    arena = StudyArena(seed)
    result = study(arena,seed,i,source,C)
    result["worlds"] = arena.archive()
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(result,f,separators=(",",":"),allow_nan=False)
    return result["totals"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    sources,files = historical(C)
    files.extend(HERE/n for n in ("MODEL.md","contract.json","run_294.py","test_294.py"))
    files.extend(V293/n for n in ("MODEL.md","contract.json","run_293.py","test_293.py"))
    files.extend(REPO/"src"/p/"__init__.py" for p in ("rfl_applicability","rfl_reopen"))
    pins = inherited_pins() | {str(p.relative_to(REPO)):digest(p) for p in files}
    queued = [(i,C["seed_start"]+i*C["repeats"]+j,x)
              for i,x in enumerate(sources) for j in range(C["repeats"])]
    write(OUT/"start.json",dict(contract=C,inputs=pins,sources=sources,utc=datetime.now(timezone.utc).isoformat()))
    started, exit = time.perf_counter(),1
    totals = Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,seed,_),x in zip(queued,pool.map(life,queued),strict=True):
                totals.update(x)
                print(seed,x["executions"],x["steps"],flush=True)
        assert totals["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/p)==h for p,h in pins.items())
        exit = 0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=exit,totals=totals,parameter_updates=0,
              unchanged=all(digest(REPO/p)==h for p,h in pins.items()),elapsed=time.perf_counter()-started,
              utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
