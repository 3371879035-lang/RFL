"""Paired actual experiments: a branch's evidence may change future practice, not accepted policies."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import gzip
import json
import time
import sys

V277 = Path(__file__).resolve().parent.parent / "elapsed_practice_credit_v277"
sys.path.insert(0, str(V277))

from delayed_route import V276, ArrivalMemory, Context, DelayedMemory, conduct, observed_discrimination

spec = spec_from_file_location("v276_pinned_physical", V276 / "run.py")
K = module_from_spec(spec)
spec.loader.exec_module(K)
G, E, F, L, W = K.G, K.E, K.F, K.L, K.W
read, restore, origins, canon, cases = K.read, K.restore, K.origins, K.canon, K.cases
window, play, sha, put, Target, nested, dlt, plan, receive = (
    K.window, K.play, K.sha, K.put, K.Target, K.nested, K.dlt, K.plan, K.receive
)
HERE = Path(__file__).resolve().parent
OUT = HERE / "run1"
C = json.loads((HERE / "contract.json").read_bytes())
ARMS = C["arms"]
DELAY = ARMS[1]


def practice(starts, a, t, initial, target, instant, delay):
    def ask(pool):
        viable = [(i, p) for i, p in pool if a.relevant(p[0])]
        menu = [(i, p) for i, p in viable if target(p[0])] or viable
        if not menu:
            return None
        table = a.table()
        estimates = [a.nominate(p[0]["point"]["atoms"], table) for i, p in menu]
        u = max(range(len(menu)), key=lambda j: round(estimates[j]["mi"], 12))
        i, pair = menu[u]
        raw = pair[0]
        played = [G.play(pair, initial, p) for p in (a.D, a.O)]
        row, revision = receive(a, f'practice/{t}/{raw["id"]}', t, raw, [r["req"] for r in played])
        evidence = observed_discrimination(raw["point"]["atoms"], table, row, revision)
        return i, dict(id=raw["id"], ready=[p[0]["id"] for _, p in menu],
                       information=estimates, target=target(raw), played=played, fact=row,
                       opened=revision, discrimination=evidence)

    return conduct(starts, *K.operations(initial), target, target.dist, Context(target), t,
                   instant, delay, C["edge_budget"], C["max_pairs"], C["depth"], ask)


def validate(seed, phase, off, initial, agents, live, draft, parent, original):
    candidate = {m: a.policy(draft[m]["rule"]) for m, a in agents.items()}
    refs = {m: a.policy(draft[m]["rule"][1]) if draft[m]["rule"] and nested(draft[m]["rule"]) else live[m]
            for m, a in agents.items()}
    aim = {m: Target(a, refs[m], candidate[m], a.rows) for m, a in agents.items()}
    changed = [m for m in ARMS if candidate[m].id != live[m].id]
    vc, ordinary, roots = window(seed, phase, off, C["validation"], initial)
    if changed:
        search, reached, pool = K.explore(
            roots, *K.operations(initial), lambda raw: any(aim[m](raw) for m in changed),
            lambda atoms: min(aim[m].dist(atoms) for m in changed), C["edge_budget"], C["depth"])
    else:
        search, reached, pool = None, [], roots
    focus = {}
    for m in changed:
        for p in [p for p in reached if aim[m](p[0])][:2]:
            focus[p[0]["id"]] = p
    for p in pool:
        if len(focus) >= C["max_focus"]:
            break
        if agents[DELAY].relevant(p[0]):
            focus.setdefault(p[0]["id"], p)
    selected = ordinary + list(focus.values())
    available = {a["id"]: a for a, _ in selected}
    actors = {m + "/current": p for m, p in live.items()}
    actors.update(original_hypothesis=original, original_parent=parent)
    for m in changed:
        actors[m + "/candidate"] = candidate[m]
        if refs[m].id != live[m].id:
            actors[m + "/parent"] = refs[m]
    outputs = play(selected, initial, actors)
    return dict(capture=vc, search=search, actual=outputs), available, candidate


def confirmation_fact(agent, epoch, raw, old, new):
    effect = dlt(old["req"], new["req"])
    if not agent.relevant(raw):
        return effect, None
    order = plan(old["chosen"]), plan(new["chosen"])
    if order not in (agent.pair, agent.pair[::-1]):
        return effect, None
    D, O = (old, new) if order == agent.pair else (new, old)
    fact, event = receive(agent, f'validation/{epoch}/{raw["id"]}', epoch, raw, [D["req"], O["req"]])
    return effect, dict(fact=fact, opened=event)


def run_case(i, path, begin, replicate):
    archive = read(path)
    source = next(o for o in origins() if o["seed"] == archive["origin"]["seed"] and o["cycle"] == archive["origin"]["cycle"])
    seed = C["seed_start"] + 10 * i + replicate
    if F.BANK is None:
        F.BANK = W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    common, _ = L.load_parent(source["source"] - 26561800)
    initial = E.Actor(common, tuple(source["scope"]), tuple(source["macro"]), source["original_rule"])
    assert initial.identity == source["before"]["root"]
    agents, live = {}, {}
    for m in ARMS:
        agents[m], h, live[m] = restore(source, begin, archive)
    parent, original = agents[DELAY].policy(h[1]), agents[DELAY].policy(h)
    assert Target(agents[DELAY], parent, original, agents[DELAY].rows).refs
    first = archive["life"][begin]["layout"]
    other = "old" if first == "shift" else "shift"
    route = {m: ArrivalMemory() for m in ARMS}
    delayed = DelayedMemory()
    life = []
    for cycle, phase in enumerate((first, other, other, first)):
        t = begin + 1 + cycle
        off = 264000 + 3000 * cycle
        capture, _, starts = window(seed, phase, off, C["departure"], initial)
        before = {m: p.state() for m, p in live.items()}
        reports, draft = {}, {}
        for m, a in agents.items():
            target = Target(a, parent, original, a.rows)
            search, answers = practice(starts, a, t, initial, target, route[m],
                                       delayed if m == DELAY else None)
            rule, kind = a.draft(t)
            reports[m] = dict(search=search, feedback=answers)
            draft[m] = dict(rule=rule, kind=kind)
        v, subjects, candidates = validate(seed, phase, off + 1000, initial, agents, live,
                                           draft, parent, original)
        for m, p in candidates.items():
            draft[m]["policy"] = p.state()
        feedback, kept = {m: [] for m in ARMS}, {m: False for m in ARMS}
        for m in ARMS:
            if candidates[m].id == live[m].id:
                continue
            a, change = agents[m], []
            for task in v["actual"]:
                old = task["results"][m + "/current"]
                new = task["results"][m + "/candidate"]
                result, observation = confirmation_fact(a, t, subjects[task["task"]], old, new)
                change += result
                if observation is not None:
                    feedback[m].append(observation)
            kept[m] = 1 in change and -1 not in change
            if kept[m]:
                live[m] = candidates[m]
        v["feedback"] = feedback
        life.append(dict(cycle=cycle, epoch=t, layout=phase, before=before, capture=capture,
                         practice=reports, draft=draft, validation=v, kept=kept,
                         after={m: p.state() for m, p in live.items()}))
    held = {}
    for phase, off in (("old", 277000), ("shift", 278000)):
        capture, normal, focus = window(seed, phase, off, C["held"], initial, True)
        held[phase] = dict(capture=capture, played=play(normal + focus, initial,
                           {**live, "original_hypothesis": original, "original_parent": parent}))
    return dict(seed=seed, case_index=i, source_v274=archive["seed"], source_round=begin,
                original_rule=source["original_rule"], fixed_pair=agents[DELAY].pair, initial_h=h,
                life=life, held=held, final={m: p.state() for m, p in live.items()})


def execute(job):
    z = run_case(*job)
    with (OUT / "data" / f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw, "wt", encoding="utf8", compresslevel=3) as f:
            json.dump(z, f, separators=(",", ":"), allow_nan=False)
    return K.tally(z)


def main():
    OUT.mkdir()
    (OUT / "data").mkdir()
    old = json.loads((V277 / "run1/start.json").read_bytes())
    pins = old["pins"]
    assert all(sha(p) == v for p, v in pins.items())
    files = "MODEL.md contract.json run.py test_activation.py".split()
    pins.update({str(HERE / p): sha(HERE / p) for p in files})
    cohort = [(p, t, z["seed"]) for p, z, t in cases()]
    assert len(cohort) == 4
    jobs = [(i, p, t, k) for i, (p, t, _) in enumerate(cohort) for k in range(C["replicates"])]
    put(OUT / "start.json", dict(utc=datetime.now(timezone.utc).isoformat(), pins=pins,
                                cohort=[(str(p), t, s) for p, t, s in cohort],
                                queue=[(i, t, k) for i, _, t, k in jobs]))
    totals = Counter()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j, c in enumerate(pool.map(execute, jobs, chunksize=1), 1):
                totals.update(c)
                if j % 4 == 0:
                    print(j, "new delayed-practice lives complete", round(time.perf_counter() - start, 3), flush=True)
        steps = sum(n for k, n in totals.items() if k.endswith("_steps"))
        assert steps <= C["upper_steps"] and all(sha(p) == v for p, v in pins.items())
        result = dict(exit=0, counts=totals, steps=steps, optimizer_steps=0, inputs=len(pins),
                      seconds=time.perf_counter() - start)
        put(OUT / "native.json", result)
        print(json.dumps(result), flush=True)
    except BaseException as e:
        put(OUT / "error.json", dict(exit=1, exception=repr(e), completed=totals))
        raise


if __name__ == "__main__":
    main()
