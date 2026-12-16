"""Use a truly observed incumbent result when selecting which real trial to buy."""
import os
for flag in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[flag] = "1"
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time

from observed_law import OutcomeLaw, code

HERE = Path(__file__).resolve().parent
V280 = HERE.parent / "practice_boundaries_v280"
sys.path.insert(0, str(V280))
import study as P
from boundary_value import ordered, partitions
K = P.K
V279 = P.V279
C = json.loads((HERE / "contract.json").read_bytes())
OUT = HERE / "run1"
ARMS = C["arms"]
ORDINARY, RELATIVE, INDEPENDENT, CONDITIONED = ARMS
H = C["horizon"]
Feedback, Live, prog, canon = K.Feedback, K.Live, K.prog, K.canon


def labs(model, entries, own):
    groups, plans = defaultdict(list), {}
    for j, (raw, _, a, b, _) in enumerate(entries):
        pair, reverse = ordered(a, b)
        groups[pair].append(raw["point"]["atoms"])
        plans[j] = (pair, reverse, code(own[raw["id"]]["req"]))
    bank = {pair: OutcomeLaw(pair, model.index.get(pair, []), states, partitions)
            for pair, states in groups.items()}
    return bank, plans


def inferred(bank, plans, entries, j, condition):
    raw = entries[j][0]
    pair, reverse, c = plans[j]
    return bank[pair].read(raw["point"]["atoms"], reverse, c, condition, H - raw["at"])


def nominate(model, mode, subjects, own, asked, rng):
    if mode in (ORDINARY, RELATIVE):
        return P.nominate(model, P.ORDINARY if mode == ORDINARY else P.SCOPE, subjects, own, asked, rng)
    menu = P.options(model, subjects, own, asked)
    if not menu:
        return None
    bank, plans = labs(model, menu, own)
    pooled = [inferred(bank, plans, menu, i, False) for i in range(len(menu))]
    i0 = max(range(len(menu)), key=lambda j: round(pooled[j]["ranking"], 14))
    revised = [inferred(bank, plans, menu, i, True) for i in range(len(menu))] if mode == CONDITIONED else pooled
    k = max(range(len(menu)), key=lambda j: round(revised[j]["ranking"], 14))
    raw, _, a, b, _ = menu[k]
    reference = menu[i0]
    compare = dict(**revised[k], independent=pooled[k], independent_index=i0,
                   independent_task=reference[0]["id"], independent_program=reference[3],
                   changed=k != i0)
    return menu[k], model.forecast(raw["point"]["atoms"], a, b, H-raw["at"]), len(menu), k, compare


def practice(mode, subject, initial, active, lab, turn, rng):
    ordinary = {raw["id"]: K.actual((raw, w), initial, active) for raw, w in subject}
    for raw, _ in subject:
        point = raw["point"]
        lab.archive_ordinary(point["public"] if point else None, ordinary[raw["id"]], f'ordinary/{raw["id"]}')
    receipts, used = [], set()
    for _ in range(C["questions"]):
        q = nominate(lab, mode, subject, ordinary, used, rng)
        if q is None:
            break
        (raw, state, a, b, provenance), forecast, options, index, meta = q
        task = raw["id"]
        before = ordinary[task]
        unused = b[0] not in lab.completed
        after = K.actual((raw, state), initial, active, b)
        rid = f"practice/{task}"
        fact, opened = lab.observe(rid, turn, raw["point"]["atoms"], a, b, (before["req"], after["req"]),
                                   forecast, "practice")
        lab.archive_ordinary(raw["point"]["public"], after, rid)
        receipts.append(dict(task=task, how=provenance, choice=index, options=options, evidence_model=meta,
                             forecast=forecast, unused_word=unused, alternate=after, fact=fact, opened=opened))
        used.add(task)
    return dict(ordinary=ordinary, questions=receipts)


def run_case(i, path, begin, rep):
    z = K.read(path)
    seed = C["seed_start"] + 10 * i + rep
    parent = z["origin"]
    source = next(r for r in K.origins() if r["seed"] == parent["seed"] and r["cycle"] == parent["cycle"])
    base, _ = K.L.load_parent(source["source"] - 26561800)
    if K.F.BANK is None:
        K.F.BANK = K.W.P.W.MapBank(K.W.P.MAPS)
        K.E.setup(K.W.P.W.DIR)
    initial = K.E.Actor(base, tuple(source["scope"]), tuple(source["macro"]), source["original_rule"])
    assert initial.identity == source["before"]["root"]
    head, _, inherited = K.restore(source, begin, z)
    fixed = tuple(map(prog, head.pair))
    fragments = K.inherited_words(z, begin)
    live = {m: Live(inherited) for m in ARMS}
    model = {m: Feedback(fixed, fragments) for m in ARMS}
    rng = Random(seed)
    first = z["life"][begin]["layout"]
    second = "old" if first == "shift" else "shift"
    life = []
    for epoch, phase in enumerate((first, second, second, first)):
        off = 321000 + 3000 * epoch
        roots = K.windows(seed, phase, off, C["practice_roots"], initial)
        panel = K.windows(seed, phase, off + 1000, C["validation_roots"], initial)
        arms = {}
        for m in ARMS:
            a, lab = live[m], model[m]
            p = practice(m, roots, initial, a, lab, epoch, rng)
            rules = lab.draft(epoch)
            candidate = a.add(rules)
            tested = K.validation(panel, initial, epoch, a, candidate, lab)
            if tested["kept"]:
                live[m] = candidate
            arms[m] = dict(current=a.state(), practice=p, rules=rules, candidate=candidate.state(),
                           validation=tested, logs_after=lab.logs[:])
        life.append(dict(cycle=epoch, region=phase, roots=[r for r, _ in roots], arms=arms,
                         validation_roots=[r for r, _ in panel]))
    held = []
    for phase, off in (("old", 333000), ("shift", 334000)):
        for raw, w in K.windows(seed, phase, off, C["held_roots_each"], initial):
            held.append(dict(raw=raw, actual={m: K.actual((raw, w), initial, a) for m, a in live.items()}))
    return dict(seed=seed, case=i, start=begin, archive=z["seed"], initial=initial.identity, fixed=fixed,
                inherited_fragments=fragments, cycles=life, held=held, final={m: a.state() for m, a in live.items()})


def job(w):
    z = run_case(*w)
    with (OUT / "data" / f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw, "wt", encoding="utf8", compresslevel=3) as f:
            json.dump(z, f, separators=(",", ":"), allow_nan=False)
    return K.tally(z)


def main():
    assert (H, C["ticks"], C["cycles"]) == (K.H, K.C["ticks"], K.C["cycles"])
    OUT.mkdir()
    (OUT / "data").mkdir()
    pins = json.loads((V280 / "run1/start.json").read_bytes())["pins"]
    for f in ("MODEL.md", "contract.json", "observed_law.py", "run_trial.py", "test_observed_law.py"):
        pins[str(HERE / f)] = K.sha(HERE / f)
    assert all(K.sha(p) == v for p, v in pins.items())
    cohort = [(p, t, z["seed"]) for p, z, t in K.cases()]
    assert len(cohort) == 4
    queue = [(i, p, t, rep) for i, (p, t, _) in enumerate(cohort) for rep in range(C["replicates"])]
    K.put(OUT / "start.json", dict(utc=datetime.now(timezone.utc).isoformat(), pins=pins,
             cohort=[(str(p), t, sid) for p, t, sid in cohort], queue=[(i, str(p), t, j) for i, p, t, j in queue]))
    n = Counter()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for i, c in enumerate(pool.map(job, queue, chunksize=1), 1):
                n.update(c)
                if i % 4 == 0:
                    print(i, "new physical lives", round(time.perf_counter() - start, 3), flush=True)
        steps = sum(v for k, v in n.items() if k.endswith("_steps"))
        assert steps <= C["upper_steps"] and all(K.sha(p) == v for p, v in pins.items())
        result = dict(exit=0, counts=n, steps=steps, optimizer_steps=0, inputs=len(pins),
                      seconds=time.perf_counter() - start)
        K.put(OUT / "native.json", result)
        print(json.dumps(result), flush=True)
    except BaseException as e:
        K.put(OUT / "error.json", dict(exit=1, completed=n, exception=repr(e)))
        raise


if __name__ == "__main__":
    main()
