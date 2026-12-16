"""Same open programme language, with a new way to ask where earlier evidence applies."""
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

from boundary_value import Boundary, ordered

HERE = Path(__file__).resolve().parent
V279 = HERE.parent / "open_program_questions_v279"
sys.path.insert(0, str(V279))
import run as K
C = json.loads((HERE / "contract.json").read_bytes())
OUT = HERE / "run1"
ARMS = C["arms"]
ORDINARY, PRIOR, SCOPE = ARMS
H = C["horizon"]
Feedback, Live, prog, canon = K.Feedback, K.Live, K.prog, K.canon


def options(model, subjects, own, asked):
    out = []
    for raw, world in subjects:
        name = raw["id"]
        row = own[name]
        if raw["point"] is None or all(row["req"]) or name in asked:
            continue
        a = prog(row["chosen"])
        for b, prov in model.offers(a, f"ordinary/{name}", True):
            out.append((raw, world, a, b, prov))
    return out


def nominate(model, mode, subjects, own, asked, rng):
    menu = options(model, subjects, own, asked)
    if not menu:
        return None

    def forecast(t):
        raw, _, a, b, _ = t
        return model.forecast(raw["point"]["atoms"], a, b, H - raw["at"])

    if mode == ORDINARY:
        i = rng.randrange(len(menu))
        return menu[i], forecast(menu[i]), len(menu), i, None
    f = [forecast(t) for t in menu]
    i0 = max(range(len(menu)), key=lambda j: round(f[j]["ranking"], 14))
    if mode == PRIOR:
        return menu[i0], f[i0], len(menu), i0, None
    flow = defaultdict(list)
    for j, (raw, _, a, b, _) in enumerate(menu):
        pair, rev = ordered(a, b)
        flow[pair].append((j, raw["point"]["atoms"], rev))
    info = {}
    for pair, slots in flow.items():
        value = Boundary(pair, model.index.get(pair, []), [x for _, x, _ in slots])
        for j, x, reverse in slots:
            info[j] = value.value(x, reverse)
    prices = [f[j]["ranking"] + info[j]["bonus"] / (H - t[0]["at"]) for j, t in enumerate(menu)]
    i = max(range(len(menu)), key=lambda j: round(prices[j], 14))
    meta = dict(**info[i], total=prices[i], plain_task=menu[i0][0]["id"], plain_program=menu[i0][3],
                plain_index=i0, changed=i != i0)
    return menu[i], f[i], len(menu), i, meta


def practice(mode, subject, initial, live, model, epoch, rng):
    normal = {raw["id"]: K.actual((raw, w), initial, live) for raw, w in subject}
    for raw, _ in subject:
        point = raw["point"]
        model.archive_ordinary(point["public"] if point else None,
                              normal[raw["id"]], f'ordinary/{raw["id"]}')
    answers, used = [], set()
    for _ in range(C["questions"]):
        proposal = nominate(model, mode, subject, normal, used, rng)
        if proposal is None:
            break
        (raw, w, a, b, source), f, n, i, boundary = proposal
        k = raw["id"]
        was_new = b[0] not in model.completed
        alternative = K.actual((raw, w), initial, live, b)
        rid = f"practice/{k}"
        r, event = model.observe(rid, epoch, raw["point"]["atoms"], a, b,
                                 (normal[k]["req"], alternative["req"]), f, "practice")
        model.archive_ordinary(raw["point"]["public"], alternative, rid)
        used.add(k)
        answers.append(dict(task=k, options=n, choice=i, how=source, unused_word=was_new,
                            boundary=boundary, fact=r, opened=event, forecast=f, alternate=alternative))
    return dict(ordinary=normal, questions=answers)


def run_case(i, old, start, j):
    archive = K.read(old)
    seed = C["seed_start"] + 10 * i + j
    old_id = archive["origin"]
    source = next(r for r in K.origins() if r["seed"] == old_id["seed"] and r["cycle"] == old_id["cycle"])
    base, _ = K.L.load_parent(source["source"] - 26561800)
    if K.F.BANK is None:
        K.F.BANK = K.W.P.W.MapBank(K.W.P.MAPS)
        K.E.setup(K.W.P.W.DIR)
    initial = K.E.Actor(base, tuple(source["scope"]), tuple(source["macro"]), source["original_rule"])
    assert initial.identity == source["before"]["root"]
    head, _, inherited = K.restore(source, start, archive)
    fixed = tuple(map(prog, head.pair))
    fragments = K.inherited_words(archive, start)
    models = {m: Feedback(fixed, fragments) for m in ARMS}
    live = {m: Live(inherited) for m in ARMS}
    first = archive["life"][start]["layout"]
    other = "shift" if first == "old" else "old"
    rng = Random(seed)
    life = []
    for t, phase in enumerate((first, other, other, first)):
        off = 301000 + 3000 * t
        roots = K.windows(seed, phase, off, C["practice_roots"], initial)
        panel = K.windows(seed, phase, off + 1000, C["validation_roots"], initial)
        block = {}
        for m, lab in models.items():
            old_actor = live[m]
            prac = practice(m, roots, initial, old_actor, lab, t, rng)
            rule = lab.draft(t)
            new_actor = old_actor.add(rule)
            val = K.validation(panel, initial, t, old_actor, new_actor, lab)
            if val["kept"]:
                live[m] = new_actor
            block[m] = dict(practice=prac, current=old_actor.state(), candidate=new_actor.state(),
                            rules=rule, validation=val, logs_after=lab.logs[:])
        life.append(dict(cycle=t, region=phase, roots=[r for r, _ in roots],
                         validation_roots=[r for r, _ in panel], arms=block))
    held = []
    for phase, off in (("old", 313000), ("shift", 314000)):
        for r, w in K.windows(seed, phase, off, C["held_roots_each"], initial):
            held.append(dict(raw=r, actual={m: K.actual((r, w), initial, p) for m, p in live.items()}))
    return dict(seed=seed, case=i, start=start, archive=archive["seed"], initial=initial.identity,
                fixed=fixed, inherited_fragments=fragments, cycles=life, held=held,
                final={m: p.state() for m, p in live.items()})


def execute(job):
    z = run_case(*job)
    with (OUT / "data" / f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw, "wt", encoding="utf8", compresslevel=3) as g:
            json.dump(z, g, separators=(",", ":"), allow_nan=False)
    return K.tally(z)


def main():
    assert C["ticks"] == K.C["ticks"] and H == K.H and C["cycles"] == K.C["cycles"]
    OUT.mkdir()
    (OUT / "data").mkdir()
    pins = json.loads((V279 / "run1/start.json").read_bytes())["pins"]
    for file in ("MODEL.md", "contract.json", "study.py", "boundary_value.py", "test_boundary_value.py"):
        pins[str(HERE / file)] = K.sha(HERE / file)
    assert all(K.sha(p) == h for p, h in pins.items())
    cohort = [(p, t, z["seed"]) for p, z, t in K.cases()]
    assert len(cohort) == 4
    jobs = [(i, p, t, j) for i, (p, t, _) in enumerate(cohort) for j in range(C["replicates"])]
    K.put(OUT / "start.json", dict(utc=datetime.now(timezone.utc).isoformat(), pins=pins,
          cohort=[(str(p), t, z) for p, t, z in cohort], queue=[(i, str(p), t, j) for i, p, t, j in jobs]))
    counts = Counter()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for i, piece in enumerate(pool.map(execute, jobs, chunksize=1), 1):
                counts.update(piece)
                if i % 4 == 0:
                    print(i, "new practice lives", round(time.perf_counter() - start, 3), flush=True)
        steps = sum(n for k, n in counts.items() if k.endswith("_steps"))
        assert steps <= C["upper_steps"] and all(K.sha(p) == h for p, h in pins.items())
        result = dict(exit=0, counts=counts, steps=steps, optimizer_steps=0, inputs=len(pins),
                      seconds=time.perf_counter() - start)
        K.put(OUT / "native.json", result)
        print(json.dumps(result), flush=True)
    except BaseException as err:
        K.put(OUT / "error.json", dict(exit=1, exception=repr(err), completed=counts))
        raise


if __name__ == "__main__":
    main()
