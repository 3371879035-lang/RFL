import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time

from relay_lab import relay_case, V256
from pursuit_lab import pursuit_case, MAPS, KERNEL

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "contract.json").read_bytes())
OUT = HERE / "run2"

def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)

def hash_path(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def measure(z):
    pairs = [p for a in z["arms"].values() for w in a["waves"] for p in
             ([s["pair"] for s in w["asks"]] + w["whole"])]
    actual = [o for p in pairs for o in (p["left"], p["right"])]
    final = [o for e in z["evaluation"] for o in e["outcomes"].values()]
    if z["domain"] == "relay":
        return dict(cases=1, opened=int(z["opened"]), warm_jobs=len(z["warmup"]["events"]),
                    paid_scope_jobs=sum(len(o["raw"]) for o in actual),
                    isolated_jobs=sum(len(o["raw"]) for o in final))
    init = [o for p in z["opening"] for o in (p["left"], p["right"])]
    starts = z["starts"] + z["held_starts"]
    return dict(cases=1, opened=int(z["opened"]), prefix_attempts=len(starts),
                prefix_terminal=sum(s["terminal"] for s in starts),
                prefix_steps=sum(len(s["prefix"]) for s in starts),
                warm_rollouts=len(init), warm_steps=sum(o["raw"]["steps"] for o in init),
                paid_scope_rollouts=len(actual), paid_scope_steps=sum(o["raw"]["steps"] for o in actual),
                isolated_rollouts=len(final), isolated_steps=sum(o["raw"]["steps"] for o in final))

def work(task):
    domain, seed = task
    if domain == "relay":
        record = [relay_case(seed, f) for f in C["relay"]["families"]]
    else:
        record = [pursuit_case(seed, C["pursuit"])]
    with gzip.open(OUT / "data" / f"{domain}_{seed}.json.gz", "xt", encoding="utf-8", compresslevel=3) as f:
        json.dump(record, f, separators=(",", ":"), allow_nan=False)
    return domain, [measure(z) for z in record]

def main():
    from collections import Counter
    OUT.mkdir()
    (OUT / "data").mkdir()
    parent = HERE.parent
    pins = [HERE / n for n in ("MODEL.md","contract.json","scope.py","relay_lab.py","pursuit_lab.py","run_study.py","test_scope.py")]
    pins += [V256 / n for n in ("learner.py","study.py","contract.json")]
    pins += [parent / "evidence_to_revision_v255" / n for n in ("mechanism.py","relay.py")]
    pins += [parent / "factor_trial_v250" / n for n in ("program.py","run1/model.pt")]
    pins += [KERNEL, *sorted(MAPS.glob("90*.npz")), *sorted(MAPS.glob("90*.dist.npy"))]
    begin = {str(p):hash_path(p) for p in pins}
    save(OUT / "start.json", dict(utc=datetime.now(timezone.utc).isoformat(), inputs=begin, parameter_optimization=False))
    t = time.perf_counter()
    tasks = [("relay", C["relay"]["seed_start"] + i) for i in range(C["relay"]["base_seeds"])]
    tasks += [("pursuit", C["pursuit"]["seed_start"] + i) for i in range(C["pursuit"]["seeds"])]
    totals = {a:Counter() for a in ("relay", "pursuit")}
    with ProcessPoolExecutor(max_workers=C["resources"]["workers"]) as pool:
        for i, (d, zs) in enumerate(pool.map(work, tasks, chunksize=1), 1):
            for v in zs:
                totals[d].update(v)
            if i % 16 == 0:
                print(f"{i}/{len(tasks)} base seeds: {time.perf_counter()-t:.1f}s", flush=True)
    assert all(hash_path(Path(p)) == sha for p,sha in begin.items())
    r, p = totals["relay"], totals["pursuit"]
    assert r["warm_jobs"] + r["paid_scope_jobs"] + r["isolated_jobs"] <= C["resources"]["max_relay_jobs"]
    assert p["warm_rollouts"] + p["paid_scope_rollouts"] + p["isolated_rollouts"] + p["prefix_attempts"] <= C["resources"]["max_pursuit_rollouts_including_terminal_prefixes"]
    receipt = dict(exit=0, counts=totals, runtime_seconds=time.perf_counter()-t,
                   input_files=len(begin), parameter_updates=0)
    save(OUT / "native.json", receipt)
    print(json.dumps(receipt), flush=True)
if __name__ == "__main__":
    main()
