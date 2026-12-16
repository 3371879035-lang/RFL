"""One native execution of the predeclared dispatch matrix."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip
import json
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

from rfl_practice import FeedbackHead, Policy
from rfl_practice.loop import choice, play, rounds
from dispatch import Dispatch, plant

C = json.loads((HERE / "contract.json").read_bytes())
OUT = HERE / "run1"


def jsonfile(path, payload):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")


def trial(seed):
    truth, life, checkpoints = {}, [], {}
    model = {m: FeedbackHead(2, split=m != "pooled_rehearsal") for m in C["arms"]}
    current = {m: Policy() for m in C["arms"]}
    arm_counts = {m: Counter() for m in C["arms"]}

    def cases(offset, n, region):
        result = []
        for i in range(offset, offset + n):
            m = plant(seed, i, region)
            truth[i] = m
            result.append(m.view(i))
        return tuple(result)

    def count(mode, events):
        for e in events:
            if e["event"] == "execution":
                arm_counts[mode]["executions"] += 1
                arm_counts[mode]["steps"] += len(e["trace"])
                arm_counts[mode][e["role"]] += 1

    port = Dispatch(truth)

    def hold(checkpoint):
        groups = {}
        for j, reg in enumerate(C["held_regions"]):
            xs = cases(100000 + 1000*checkpoint + 100*j, C["held_each"], reg)
            arms = {}
            for arm in C["arms"]:
                events = []
                for case in xs:
                    play(port, events, "held", case, choice(current[arm], case))
                count(arm, events)
                arms[arm] = events
            groups[reg] = arms
        checkpoints[checkpoint] = groups

    hold(0)
    for i, region in enumerate(C["epoch_regions"]):
        roots = cases(i*1000, C["ordinary"], region)
        panel = cases(i*1000+100, C["validation"], region)
        stage = dict(region=region, arms={})
        for arm in C["arms"]:
            official, candidate = rounds(port, roots, panel, current[arm], model[arm],
                                         arm, Random(seed * 65537 + i), C)
            count(arm, official["events"])
            arm_counts[arm]["kept"] += official["validation"]["kept"]
            if official["validation"]["kept"]:
                current[arm] = candidate
            stage["arms"][arm] = official
        life.append(stage)
        if i+1 in C["held_after"]:
            hold(i+1)
    payload = dict(seed=seed, worlds={i: asdict(p) for i, p in truth.items()}, life=life,
                   held=checkpoints, final={m: asdict(p) for m, p in current.items()},
                   totals=arm_counts)
    with (OUT / "data" / f"{seed}.json.gz").open("xb") as raw:
        with gzip.open(raw, "wt", encoding="utf8", compresslevel=3) as f:
            json.dump(payload, f, separators=(",",":"), allow_nan=False)
    return arm_counts


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def main():
    OUT.mkdir()
    (OUT / "data").mkdir()
    files = [HERE / name for name in ("MODEL.md", "contract.json", "run.py", "dispatch.py", "test_head.py")]
    files += [REPO / "src" / "rfl_practice" / p for p in ("__init__.py", "loop.py")]
    pins = {str(f.relative_to(REPO)): digest(f) for f in files}
    started = datetime.now(timezone.utc).isoformat()
    before = time.perf_counter()
    jsonfile(OUT / "start.json", dict(utc=started, inputs=pins, contract=C, optimiser_updates=0,
            git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()))
    status = 1
    totals = {m: Counter() for m in C["arms"]}
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed, arms in zip(C["seeds"], pool.map(trial, C["seeds"])):
                for key, counts in arms.items():
                    totals[key].update(counts)
                print(seed, [(m, n["executions"], n["kept"]) for m, n in arms.items()], flush=True)
        assert sum(n["executions"] for n in totals.values()) <= C["max_executions"]
        assert sum(n["steps"] for n in totals.values()) <= C["max_steps"]
        assert pins == {str(f.relative_to(REPO)): digest(f) for f in files}
        status = 0
    except Exception:
        (OUT / "failure.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        jsonfile(OUT / "exit.json", dict(code=status, elapsed=time.perf_counter()-before,
                 utc_stop=datetime.now(timezone.utc).isoformat(), totals=totals, optimiser_updates=0,
                 input_hashes_unchanged=pins == {str(f.relative_to(REPO)): digest(f) for f in files}))


if __name__ == "__main__":
    main()
