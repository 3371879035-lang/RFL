"""Second physical port: the same head takes only a visible Chase frame and real receipts."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

from run import digest, jsonfile, HERE, REPO
from rfl_practice import FeedbackHead, Policy, outcome
from rfl_practice.loop import Case, Receipt, choice, play, rounds

WORLD = HERE.parent / "spatial_feedback_v179"
MAPS = HERE.parent / "spatial_feedback_v178" / "evidence_prepare" / "maps"
sys.path.insert(0, str(WORLD))
from world import DIR, MAP_IDS, MapBank, World

C = json.loads((HERE / "chase_contract.json").read_bytes())
OUT = HERE / "chase1"
DIRS = tuple(tuple(map(int, v)) for v in DIR)
H = C["steps_per_execution"]


def coordinates(image):
    z, x = image.nonzero()
    return tuple(zip(x.tolist(), z.tolist()))


def dist(x, z, points, default=16):
    return min((max(abs(x-a), abs(z-b)) for a, b in points), default=default)


def surroundings(o):
    return coordinates(o.image[1]), coordinates(o.image[3] | o.image[4])


def default(o, previous):
    treasure, danger = surroundings(o)
    origin = dist(10, 10, treasure)
    best = None
    for action, (dx, dz) in enumerate(DIRS + DIRS):
        if not o.legal[action]:
            continue
        if action >= 8 and dist(10, 10, danger) > 5:
            continue
        step = 1 if action < 8 else (8 if dx and dz else 10)
        if action >= 8:
            while step and not o.local_roads[10+step*dz, 10+step*dx]:
                step -= 1
        elif not o.local_roads[10+dz, 10+dx]:
            continue
        if not step:
            continue
        x, z = 10+step*dx, 10+step*dz
        safety = dist(x, z, danger)
        new_distance = dist(x, z, treasure)
        revisit = (o.hero[0]+step*dx, o.hero[1]+step*dz) in previous[-6:]
        utility = 5*min(safety, 5) + 2*(origin-new_distance) - 2*revisit - 3*(action >= 8)
        rank = (utility, -action)
        if best is None or rank > best:
            best = rank
    return -best[1] if best is not None else 0


class ChasePort:
    def __init__(self, seed):
        self.seed = seed
        self.bank = MapBank(MAPS)
        self.copy = {}

    def open(self, id, region):
        slot = id if region == "train" else 4*id+1+2*(id%2)
        w = World(self.bank, self.seed, region, slot)
        o = w.observe()
        treasure, danger = surroundings(o)
        x = (dist(10, 10, danger), dist(10, 10, treasure),
             len(treasure), sum(bool(o.local_roads[10+dz, 10+dx]) for dx, dz in DIRS))
        self.copy[id] = dict(region=region, slot=slot, frame=x, map=w.map_id, scenario=w.mode)
        return Case(id, x, (), H)

    @staticmethod
    def menu(case, programme, fragments):
        candidates = {(), *((i,) for i in range(16))}
        if len(programme) == 1:
            candidates.update(programme+(a,) for a in fragments if programme[0] < 8 or a < 8)
        return tuple(sorted(candidates - {programme}))

    def run(self, case, programme):
        s = self.copy[case.id]
        w = World(self.bank, self.seed, s["region"], s["slot"])
        o = w.observe()
        path, trace = [], []
        while w.t < H and not w.done:
            a = programme[w.t] if w.t < len(programme) else default(o, path)
            path.append(o.hero)
            o, f = w.step(a)
            trace.append((a, o.hero, f.pickup, f.captured, f.buff_pickup))
        return Receipt(outcome((not trace[-1][3] and len(trace) == H, any(row[2] for row in trace))),
                       tuple(sorted({row[0] for row in trace})), tuple(trace))


def life(seed):
    port = ChasePort(seed)
    arms = C["arms"]
    heads = {a: FeedbackHead(2, split=a != "pooled_rehearsal") for a in arms}
    current = {a: Policy() for a in arms}
    epochs = []
    for i, region in enumerate(C["regions"]):
        cases = tuple(port.open(i*100+n, region) for n in range(C["ordinary"]))
        panel = tuple(port.open(i*100+40+n, region) for n in range(C["validation"]))
        block = {}
        for a in arms:
            result, proposal = rounds(port, cases, panel, current[a], heads[a], a,
                                      Random(seed*65537+i), C)
            if result["validation"]["kept"]:
                current[a] = proposal
            block[a] = result
        epochs.append(block)
    held = {a: [] for a in arms}
    for i, region in enumerate(("train", "held")):
        panel = tuple(port.open(500+i*20+n, region) for n in range(C["held_each"]))
        for a in arms:
            for case in panel:
                play(port, held[a], "held", case, choice(current[a], case))
    obj = dict(seed=seed, worlds=port.copy, life=epochs, held=held,
               final={a: asdict(p) for a, p in current.items()})
    with (OUT / f"{seed}.json.gz").open("xb") as stream:
        with gzip.open(stream, "wt", encoding="utf8", compresslevel=3) as f:
            json.dump(obj, f, separators=(",",":"), allow_nan=False)
    return sum(len(e["trace"]) for b in epochs for h in b.values() for e in h["events"]
               if e["event"] == "execution") + sum(len(e["trace"]) for a in held.values() for e in a)


def main():
    OUT.mkdir()
    files = [HERE / p for p in ("MODEL.md", "chase_contract.json", "chase_native.py", "run.py")]
    files += [REPO / "src" / "rfl_practice" / p for p in ("__init__.py", "loop.py")]
    files += [WORLD / "world.py"] + [MAPS / f"{i}{p}" for i in MAP_IDS for p in (".npz", ".dist.npy")]
    inputs = {str(f.relative_to(REPO)): digest(f) for f in files}
    jsonfile(OUT / "start.json", dict(contract=C, inputs=inputs))
    started = time.perf_counter()
    steps, code = 0, 1
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for s, n in zip(C["seeds"], pool.map(life, C["seeds"])):
                steps += n
                print(s, n, flush=True)
        assert steps <= C["max_steps"]
        assert inputs == {str(f.relative_to(REPO)): digest(f) for f in files}
        code = 0
    except Exception:
        (OUT / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        jsonfile(OUT / "exit.json", dict(code=code, steps=steps, elapsed=time.perf_counter()-started,
                 optimiser_updates=0, inputs_unchanged=inputs == {str(f.relative_to(REPO)): digest(f) for f in files}))


if __name__ == "__main__":
    main()
