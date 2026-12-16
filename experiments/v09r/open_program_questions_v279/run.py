"""Native test of self-chosen, executable feedback questions and whole retention."""
import os
for n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[n] = "1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
import gzip
import hashlib
import json
import time

from program_questions import Feedback, delta, prog, recommendation

HERE = Path(__file__).resolve().parent
V278 = HERE.parent / "elapsed_practice_credit_v278"
spec = spec_from_file_location("v278_pinned_interpreter", V278 / "run.py")
P = module_from_spec(spec)
spec.loader.exec_module(P)
G, E, F, L, W = P.G, P.E, P.F, P.L, P.W
canon, cases, restore, read, origins, put, sha = P.canon, P.cases, P.restore, P.read, P.origins, P.put, P.sha
C = json.loads((HERE / "contract.json").read_bytes())
OUT = HERE / "run1"
ARMS = C["arms"]
FIXED, ORDINARY, SELF = ARMS
H = C["horizon"]
TAIL = "local_revision"


def identifier(body):
    return hashlib.sha256(json.dumps(body, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Live:
    def __init__(self, original, layers=()):
        self.original = original
        self.layers = layers
        self.id = identifier(("v279/live", original.id, layers))

    def at(self, point):
        x = point["atoms"]
        p = self.original.at(x) if point["legacy"] else ((), True)
        for clauses in self.layers:
            p = recommendation(clauses, x, p)
        return p

    def add(self, rules):
        return Live(self.original, (*self.layers, rules)) if rules else self

    def state(self):
        return dict(id=self.id, original=self.original.state(), layers=self.layers)


def checkpoint(seed, region, slot, desired, initial):
    name = "v269-shift" if region == "shift" else "train"
    r = L.Runner(F.fresh(seed, name, slot), initial.base)
    selected = None
    while r.active():
        frame = r.frame()
        if r.w.t >= desired and frame is not None:
            atoms, public = E.public_values(r.o, frame, r.recent, r.last, True)
            historic = F.M.key(initial.base.rep, frame) == initial.scope and initial.net.at(atoms)
            selected = dict(atoms=atoms, public=public, legacy=bool(historic))
            break
        r.act(frame)
    raw = dict(id=str(slot), copy_seed=seed, phase=region, at=r.w.t, desired=desired,
               map=int(r.w.map_id), point=selected, prefix=r.trace, steps=len(r.trace), complete=not r.active())
    return raw, r if selected is not None else None


def windows(seed, phase, offset, number, initial):
    return [checkpoint(seed, phase, offset + 2 * j + int(phase == "shift"),
                       C["ticks"][j % len(C["ticks"])], initial)
            for j in range(number)]


def actual(pair, initial, actor, forced=None):
    x, state = pair
    if state is None:
        return G.play((x, None), initial, actor)
    p = actor.at(x["point"]) if forced is None else forced
    return G.finish(x, state, initial, p, actor.id if forced is None else identifier(("v279/probe", actor.id, p)))


def inherited_words(z, end):
    proven = {}
    for c in z["life"][:end + 1]:
        for q in c["practice"]["played"][TAIL]:
            for r in q["played"]:
                p = prog(r["chosen"])
                for tick, token, _ in r["slots"]:
                    if tick < len(p[0]):
                        proven.setdefault(token, ("historical", z["seed"], q["fact"]["id"], tick))
    return proven


def choose_question(model, m, subjects, ordinary, asked, rng):
    opts = []
    for raw, window in subjects:
        row = ordinary[raw["id"]]
        if raw["point"] is None or all(row["req"]) or raw["id"] in asked:
            continue
        a = prog(row["chosen"])
        for b, how in model.offers(a, f'ordinary/{raw["id"]}', m != FIXED):
            opts.append((raw, window, a, b, how))
    if not opts:
        return None
    def prediction(q):
        r, _, a, b, _ = q
        return model.forecast(r["point"]["atoms"], a, b, H - r["at"])
    if m == ORDINARY:
        j = rng.randrange(len(opts))
        return opts[j], prediction(opts[j]), len(opts), j
    preds = [prediction(q) for q in opts]
    j = max(range(len(opts)), key=lambda z: round(preds[z]["ranking"], 14))
    return opts[j], preds[j], len(opts), j


def practice(m, subject, initial, live, model, epoch, rng):
    normal = {raw["id"]: actual((raw, w), initial, live) for raw, w in subject}
    for raw, _ in subject:
        r = raw["point"]
        model.archive_ordinary(r["public"] if r is not None else None,
                              normal[raw["id"]], f'ordinary/{raw["id"]}')
    answers = []
    asked = set()
    for _ in range(C["questions"]):
        got = choose_question(model, m, subject, normal, asked, rng)
        if got is None:
            break
        (raw, w, a, b, source), forecast, n, choice = got
        k = raw["id"]
        first = normal[k]
        unused_word = b[0] not in model.completed
        second = actual((raw, w), initial, live, b)
        identity = f'practice/{k}'
        fact, opened = model.observe(identity, epoch, raw["point"]["atoms"], a, b,
                                     (first["req"], second["req"]), forecast, "practice")
        model.archive_ordinary(raw["point"]["public"], second, identity)
        asked.add(k)
        answers.append(dict(task=k, alternate=second, forecast=forecast, how=source,
                            options=n, choice=choice, unused_word=unused_word, fact=fact, opened=opened))
    return dict(ordinary=normal, questions=answers)


def validation(subject, initial, epoch, live, contender, model):
    before = {r["id"]: actual((r, w), initial, live) for r, w in subject}
    after, learned, d = {}, [], []
    if contender.id != live.id:
        for raw, w in subject:
            k = raw["id"]
            current = before[k]
            new = actual((raw, w), initial, contender)
            after[k] = new
            d += delta(current["req"], new["req"])
            if raw["point"] is None or current["chosen"] == new["chosen"]:
                continue
            a, b = prog(current["chosen"]), prog(new["chosen"])
            x = raw["point"]["atoms"]
            p = model.forecast(x, a, b, H - raw["at"])
            fid = f'whole/{k}'
            r, u = model.observe(fid, epoch, x, a, b, (current["req"], new["req"]), p, "whole")
            learned.append(dict(task=k, fact=r, opened=u, forecast=p))
            for who, rr in (("before", current), ("after", new)):
                model.archive_ordinary(raw["point"]["public"], rr, f"{fid}/{who}")
    kept = 1 in d and -1 not in d
    return dict(current=before, candidate=after, learned=learned, kept=kept)


def case(i, old, start, rep):
    z = read(old)
    seed = C["seed_start"] + 10 * i + rep
    origin = z["origin"]
    source = next(x for x in origins() if x["seed"] == origin["seed"] and x["cycle"] == origin["cycle"])
    base, _ = L.load_parent(source["source"] - 26561800)
    if F.BANK is None:
        F.BANK = W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    initial = E.Actor(base, tuple(source["scope"]), tuple(source["macro"]), source["original_rule"])
    assert initial.identity == source["before"]["root"]
    old_head, _, inherited = restore(source, start, z)
    fixed = tuple(map(prog, old_head.pair))
    fragments = inherited_words(z, start)
    live = {m: Live(inherited) for m in ARMS}
    heads = {m: Feedback(fixed, fragments) for m in ARMS}
    rng = Random(seed)
    first = z["life"][start]["layout"]
    other = "shift" if first == "old" else "old"
    episodes = []
    for turn, phase in enumerate((first, other, other, first)):
        off = 284000 + 3000 * turn
        roots = windows(seed, phase, off, C["practice_roots"], initial)
        panel = windows(seed, phase, off + 1000, C["validation_roots"], initial)
        marks = {}
        for m in ARMS:
            lab = heads[m]
            p = practice(m, roots, initial, live[m], lab, turn, rng)
            rules = lab.draft(turn)
            cand = live[m].add(rules)
            v = validation(panel, initial, turn, live[m], cand, lab)
            marks[m] = dict(practice=p, current=live[m].state(), rules=rules, candidate=cand.state(),
                            validation=v, logs_after=lab.logs[:])
            if v["kept"]:
                live[m] = cand
        episodes.append(dict(cycle=turn, region=phase, roots=[r for r, _ in roots],
                             validation_roots=[r for r, _ in panel], arms=marks))
    hold = []
    for phase, off in (("old", 297000), ("shift", 298000)):
        pool = windows(seed, phase, off, C["held_roots_each"], initial)
        for r, state in pool:
            hold.append(dict(raw=r, actual={m: actual((r, state), initial, a) for m, a in live.items()}))
    return dict(seed=seed, case=i, archive=z["seed"], start=start, fixed=fixed, inherited_fragments=fragments,
                initial=initial.identity, cycles=episodes, held=hold,
                final={m: q.state() for m, q in live.items()})


def tally(z):
    n = Counter(lives=1)
    for c in z["cycles"]:
        n["cycles"] += 1
        for part in ("roots", "validation_roots"):
            n[part + "_steps"] += sum(x["steps"] for x in c[part])
        for m, a in c["arms"].items():
            r, v = a["practice"], a["validation"]
            n[m + "_practice_steps"] += sum(e["steps"] for e in r["ordinary"].values())
            n[m + "_alternate_steps"] += sum(e["alternate"]["steps"] for e in r["questions"])
            n[m + "_questions"] += len(r["questions"])
            for role in ("current", "candidate"):
                n[m + "_" + role + "_verify_steps"] += sum(s["steps"] for s in v[role].values())
    n["held_tasks"] += len(z["held"])
    n["held_prefix_steps"] += sum(x["raw"]["steps"] for x in z["held"])
    n["held_suffix_steps"] += sum(row["steps"] for x in z["held"] for row in x["actual"].values())
    return n


def execute(args):
    z = case(*args)
    with (OUT / "data" / f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw, "wt", encoding="utf-8", compresslevel=3) as f:
            json.dump(z, f, separators=(",", ":"), allow_nan=False)
    return tally(z)


def main():
    OUT.mkdir()
    (OUT / "data").mkdir()
    prior = json.loads((V278 / "run1/start.json").read_bytes())
    pins = prior["pins"]
    for f in ("MODEL.md", "contract.json", "program_questions.py", "run.py", "test_questions.py"):
        pins[str(HERE / f)] = sha(HERE / f)
    assert all(sha(p) == h for p, h in pins.items())
    cohort = [(p, u, z["seed"]) for p, z, u in cases()]
    assert len(cohort) == 4
    jobs = [(i, p, t, q) for i, (p, t, _) in enumerate(cohort) for q in range(C["replicates"])]
    put(OUT / "start.json", dict(utc=datetime.now(timezone.utc).isoformat(), pins=pins,
                                 cohort=[(str(p), t, sid) for p, t, sid in cohort], queue=jobs_to_wire(jobs)))
    result = Counter()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for i, row in enumerate(pool.map(execute, jobs, chunksize=1), 1):
                result.update(row)
                if i % 4 == 0:
                    print(i, "lives", round(time.perf_counter() - start, 3), flush=True)
        steps = sum(v for k, v in result.items() if k.endswith("_steps"))
        assert steps <= C["upper_steps"] and all(sha(p) == h for p, h in pins.items())
        out = dict(exit=0, counts=result, steps=steps, optimizer_steps=0, inputs=len(pins),
                   seconds=time.perf_counter() - start)
        put(OUT / "native.json", out)
        print(json.dumps(out))
    except BaseException as e:
        put(OUT / "error.json", dict(exit=1, completed_first_lives=result, exception=repr(e)))
        raise


def jobs_to_wire(jobs):
    return [(i, str(p), t, q) for i, p, t, q in jobs]


if __name__ == "__main__":
    main()
