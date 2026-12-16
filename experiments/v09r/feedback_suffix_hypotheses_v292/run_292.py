"""Grow a testable next intervention from actual repeated failure, then try the whole."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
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
V291 = HERE.parent/"calibrated_third_feedback_v291"
sys.path[:0] = [str(REPO/"src"), str(V291)]
from run_291 import enrol, Arena, Policy, emit, write, digest, V290, V289, V288, V287, V286, V284, PREV
from arena import Session
from rfl_calibration import Notebook
from rfl_retention import select
from rfl_sequences import Program, beats, composition, head_move, interaction, loci, single_actions

C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"


class PlanSession(Session):
    def __init__(self, spec, program):
        super().__init__(spec, program.anchor, None)
        self.program = program

    def inspect(self):
        row = super().inspect()
        if row is None:
            return None
        at, job = row
        a = self.program.action(at.t, at.x, at.base, self.trace)
        return replace(at, action=a), job


class StudyArena(Arena):
    def session(self, root, actor, override=None):
        if isinstance(actor, Program):
            assert override is None
            return PlanSession(self.specs[root], actor)
        return super().session(root, actor, override)


def execute(arena, events, case, role, actor, arm="shared"):
    emit(events, role, case, arena.session(case, actor).finish())
    r = events[-1]
    r["arm"] = arm
    return r


def tally(journal):
    totals = defaultdict(Counter)
    for r in journal:
        if r["kind"] == "run":
            q = totals[r.get("arm", "shared")]
            q["executions"] += 1
            q["steps"] += len(r["trace"])
            q[r["role"]] += 1
    return {a: dict(q) for a, q in totals.items()}


def anchor_trials(arena, events, anchor, link, seed, c):
    arms = c["arms"]
    shared = Notebook()
    books = {a: Notebook() for a in arms}
    quality = {a: defaultdict(list) for a in arms}
    t = link.tick
    n = c["neighbors"]
    rng = Random(seed*52313)

    def receive(x, begin=-1):
        shared.receive(x, begin)
        for book in books.values():
            book.receive(x, begin)

    for i, region in enumerate(c["banks"]):
        bank = arena.allocate(10000+i*1000, c["ordinary_per_bank"], region)
        actual = {}
        for root in bank:
            run = execute(arena, events, root, "ordinary_anchor", anchor)
            actual[root] = run
            receive(run)
        possible = []
        for root, r in actual.items():
            if r["result"] == 3 or t >= len(r["trace"]):
                continue
            at = r["trace"][t]["at"]
            if link.parent.action(t, at["x"], at["base"]) != at["action"]:
                possible.append(root)
        eligible = rng.sample(possible, min(c["follow_roots_per_bank"], len(possible)))
        events.append(dict(kind="review_bank", bank=i, roots=bank, eligible=possible, selected=eligible))

        for root in eligible:
            r = actual[root]
            p = execute(arena, events, root, "parent", link.parent)
            assert r["trace"][:t] == p["trace"][:t] and r["trace"][t]["at"]["x"] == p["trace"][t]["at"]["x"]
            receive(p, t)
            if p["result"] == 3:
                continue
            moment, hscore = head_move(shared, root, r, p, t, n, rng.random())
            head = Program(anchor, (moment,))
            events.append(dict(kind="head_question", case=root, move=asdict(moment), likelihood=hscore))
            h = execute(arena, events, root, "head", head)
            assert h["trace"][:t] == r["trace"][:t] and h["trace"][t]["at"]["action"] == moment.after
            receive(h, t)
            y0, yp, yh = (x["result"] for x in (r, p, h))
            for a in arms:
                quality[a][head].append((root, yh, (y0, yp), beats(yh, (y0, yp))))
            options = loci(r, p, h, t)
            if not options:
                continue
            u, v = rng.random(), rng.random()
            proposals = {}
            for arm in arms:
                if arm == "one_step":
                    moves, reason = single_actions(books[arm], root, r, p, moment, n, u, v)
                else:
                    moves, reason = composition(books[arm], root, r, p, h, moment, options, arm, n, u, v)
                proposals[arm] = (tuple(Program(anchor, m) for m in moves), reason)
            events.append(dict(kind="questions", case=root, head=asdict(moment), options=options, u=u, v=v,
                               proposals={a: dict(programs=[asdict(x) for x in ps], reason=reason)
                                          for a, (ps, reason) in proposals.items()}))

            for arm, (programs, reason) in proposals.items():
                z = [execute(arena, events, root, "test_"+str(j), x, arm) for j, x in enumerate(programs)]
                draws = [a["result"] for a in z]
                study = dict(kind="answers", case=root, arm=arm, known=[y0, yp, yh], new=draws)
                for j, (program, e) in enumerate(zip(programs, z, strict=True)):
                    k = program.moves[-1].tick
                    prior = h if len(program.moves)>1 else r
                    assert prior["trace"][:k] == e["trace"][:k]
                    assert e["trace"][k]["at"]["action"] == program.moves[-1].after
                    books[arm].receive(e, k)
                    if len(program.moves) == 1:
                        refs = (y0, yp)
                        supported = beats(e["result"], refs)
                    else:
                        refs = (y0, yp, yh, draws[0])
                        g = reason["target"]["goal"]
                        supported = beats(e["result"], refs) and bool(e["result"] & g)
                        study.update(goal=g, interaction=interaction(y0, yh, draws[0], draws[1]),
                                     source_support=supported)
                    quality[arm][program].append((root, e["result"], refs, supported))
                events.append(study)
    return quality


def shortlist(observed):
    live = [(actor, rows) for actor, rows in observed.items() if any(r[-1] for r in rows)]

    def rank(entry):
        rows = entry[1]
        harm = sum(any(x & ~y for x in refs) for _, y, refs, _ in rows)
        return -harm, sum(r[-1] for r in rows), len(rows)

    best = sorted(live, key=rank, reverse=True)
    two = next((p for p in best if len(p[0].moves)>1), None)
    chosen = ([] if two is None else [two])+[p for p in best if len(p[0].moves)==1]
    return chosen[:2]


def release(arena, events, arm, policies, ids, seed, phase):
    answers = {k: [] for k in policies}
    for root in ids:
        for k, p in policies.items():
            answers[k].append(execute(arena, events, root, phase+"_"+k, p, arm))
    profiles = {k: tuple(r["result"] for r in rr) for k, rr in answers.items()}
    steps = {k: sum(len(r["trace"]) for r in rr) for k, rr in answers.items()}
    order = list(policies)
    Random(seed*15083+len(phase)).shuffle(order)
    choice = select(profiles, steps, tuple(order))
    events.append(dict(kind=phase+"_choice", arm=arm, choice=choice))
    return policies[choice["role"]], choice


def grouped(arena, offset, regions, each):
    return tuple(root for i, reg in enumerate(regions)
                 for root in arena.allocate(offset+i*100, each, reg))


def study(arena, seed, c):
    startup, anchor, link, _ = enrol(arena, seed, c)
    events = []
    final = {}
    if anchor is not None:
        quality = anchor_trials(arena, events, anchor, link, seed, c)
        panel = grouped(arena, 20000, c["recheck_regions"], c["panel"]//len(c["recheck_regions"]))
        normal = grouped(arena, 30000, c["post_regions"], c["post_each"])
        recheck = grouped(arena, 40000, c["recheck_regions"], c["panel"]//len(c["recheck_regions"]))
        held = grouped(arena, 50000, c["held_regions"], c["held_each"])
        for arm in c["arms"]:
            chosen = shortlist(quality[arm])
            policies = {"current": anchor}
            sources = {}
            for i, (actor, rows) in enumerate(chosen):
                name = "p"+str(i+1)
                policies[name] = actor
                sources[name] = rows
            events.append(dict(kind="whole_candidates", arm=arm, programs={k: asdict(x)
                          for k, x in policies.items()}, sources=sources))
            keep, _ = release(arena, events, arm, policies, panel, seed, "whole")
            for root in normal:
                execute(arena, events, root, "ordinary_after", keep, arm)
            candidates = {"current": keep}
            if keep != anchor:
                candidates["anchor"] = anchor
            stay, _ = release(arena, events, arm, candidates, recheck, seed, "recheck")
            for root in held:
                execute(arena, events, root, "held", stay, arm)
            final[arm] = asdict(stay)
    before = [e for x in startup for e in x["record"]["feedback"]["events"]]
    return dict(seed=seed, startup=startup, anchor=asdict(anchor) if anchor is not None else None,
                lineage=asdict(link) if link is not None else None, events=events, final=final,
                totals=tally(before+events))


def life(seed):
    arena = StudyArena(seed)
    z = study(arena, seed, C)
    z["worlds"] = arena.archive()
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw, "wt", compresslevel=3, encoding="utf8") as f:
            json.dump(z, f, separators=(",", ":"), allow_nan=False)
    return z["anchor"] is not None, z["totals"]


def inputs():
    paths = [HERE/n for n in ("MODEL.md", "contract.json", "run_292.py", "test_292.py")]
    for folder in (V291, V290, V289, V288, V287, V286):
        paths.extend((folder/"contract.json", folder/("run_"+folder.name.rsplit("_v",1)[1]+".py")))
    paths += [V286/"arena.py", PREV/"port.py", V284/"dispatch.py"]
    paths += [REPO/"src"/x for x in ("rfl_sequences/__init__.py", "rfl_calibration/__init__.py",
        "rfl_third/__init__.py", "rfl_retention/__init__.py", "rfl_whole_choice/__init__.py",
        "rfl_directional/__init__.py", "rfl_hypotheses/__init__.py", "rfl_decisions/__init__.py",
        "rfl_practice/__init__.py", "rfl_practice/loop.py")]
    return {str(p.relative_to(REPO)):digest(p) for p in paths}


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    pins = inputs()
    began, status = time.perf_counter(), 1
    seeds = range(C["seed_start"], C["seed_start"]+C["candidates"])
    write(OUT/"start.json", dict(utc=datetime.now(timezone.utc).isoformat(),
                                 contract=C, inputs=pins))
    totals = defaultdict(Counter)
    enrolled = []
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed, (inside, counts) in zip(seeds, pool.map(life, seeds), strict=True):
                if inside:
                    enrolled.append(seed)
                for a, q in counts.items():
                    totals[a].update(q)
                print(seed, inside, sum(x["steps"] for x in counts.values()), flush=True)
        assert sum(q["steps"] for q in totals.values()) <= C["max_physical_steps"]
        assert inputs() == pins
        status = 0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json", dict(code=status, totals=totals, enrolled=enrolled,
                                   elapsed=time.perf_counter()-began, parameter_updates=0,
                                   unchanged=inputs()==pins, utc=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    main()
