"""Put outcome evidence in a genuine pre-action proposal and perform that whole proposal."""
import os
for flag in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[flag] = "1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time

HERE = Path(__file__).resolve().parent
V281 = HERE.parent / "observed_result_feedback_v281"
sys.path.insert(0, str(V281))
import run_trial as R
from prospective import Experience, prepare, forecast

K = R.K
canon, prog, Feedback, Live = R.canon, R.prog, R.Feedback, R.Live
C = json.loads((HERE / "contract.json").read_bytes())
OUT = HERE / "run1"
ARMS = C["arms"]
RANDOM, DIAGNOSTIC, PAIRED, ALL = ARMS
H = C["horizon"]


class Actor:
    def __init__(self, parent, rules):
        self.parent, self.rules = parent, tuple(rules)
        self.id = K.identifier(("v282/ex-ante-actor", parent.id, self.rules))

    def at(self, point):
        u = self.parent.at(point)
        x = point["atoms"]
        candidate, score = u, 0.
        for r in self.rules:
            if r["a"] != u:
                continue
            value = round(forecast(r,x)["advantage"], 12)
            if value > score:
                candidate, score = r["b"], value
        return candidate

    def state(self):
        return dict(id=self.id, parent=self.parent.state(), rules=self.rules)

def build(m, base, clauses, lab, memory, omit_success=False):
    if not clauses:
        return base
    if m in (RANDOM, DIAGNOSTIC):
        return base.add(clauses)
    prepared = []
    for c in clauses:
        a,b = c["a"], c["b"]
        pair = tuple(sorted((a,b)))
        rows = memory.samples(lab, a, m == ALL, omit_success)
        prepared.append(prepare(c, rows, lab.index[pair]))
    return Actor(base, prepared)


def routine(m, pool, initial, active, lab, memory, epoch, rng):
    method = R.ORDINARY if m == RANDOM else R.CONDITIONED
    acted = R.practice(method, pool, initial, active, lab, epoch, rng)
    for subject, _ in pool:
        memory.observe(subject["point"], acted["ordinary"][subject["id"]])
    return acted


def observer_targets(panel, actual, alternate):
    return [(p,w) for p,w in panel if p["point"] is not None and actual.at(p["point"]) != alternate.at(p["point"])]


def run_case(i, path, begin, rep):
    archive = K.read(path)
    seed = C["seed_start"] + 10*i + rep
    parent = archive["origin"]
    source = next(r for r in K.origins() if r["seed"] == parent["seed"] and r["cycle"] == parent["cycle"])
    base, _ = K.L.load_parent(source["source"] - 26561800)
    if K.F.BANK is None:
        K.F.BANK = K.W.P.W.MapBank(K.W.P.MAPS)
        K.E.setup(K.W.P.W.DIR)
    initial = K.E.Actor(base, tuple(source["scope"]), tuple(source["macro"]), source["original_rule"])
    assert initial.identity == source["before"]["root"]
    head, _, inherited = K.restore(source, begin, archive)
    fixed = tuple(map(prog, head.pair))
    fragments = K.inherited_words(archive, begin)
    actors = {m: Live(inherited) for m in ARMS}
    methods = {m: Feedback(fixed, fragments) for m in ARMS}
    diaries = {m: Experience() for m in ARMS}
    rng = Random(seed)
    first = archive["life"][begin]["layout"]
    second = "old" if first == "shift" else "shift"
    life = []
    for epoch, phase in enumerate((first, second, second, first)):
        off = 341000 + 3000*epoch
        roots = K.windows(seed, phase, off, C["practice_roots"], initial)
        panel = K.windows(seed, phase, off+1000, C["validation_roots"], initial)
        block = {}
        for m in ARMS:
            live, lab, mem = actors[m], methods[m], diaries[m]
            got = routine(m, roots, initial, live, lab, mem, epoch, rng)
            claims = lab.draft(epoch)
            proposal = build(m, live, claims, lab, mem)
            inspection = None
            if m == ALL:
                alone = build(PAIRED, live, claims, lab, mem)
                witnessing = observer_targets(panel, proposal, alone)
                inspection = dict(paired=alone.state(), realised={p["id"]: K.actual((p,w),initial,alone)
                                                                 for p,w in witnessing})
            verifying = K.validation(panel, initial, epoch, live, proposal, lab)
            if verifying["kept"]:
                actors[m] = proposal
            block[m] = dict(practice=got, rules=claims, current=live.state(), candidate=proposal.state(),
                            validation=verifying, observer=inspection, logs_after=lab.logs[:])
        life.append(dict(cycle=epoch,region=phase,roots=[r for r,_ in roots],arms=block,
                         validation_roots=[r for r,_ in panel]))
    held = []
    for phase, off in (("old",353000),("shift",354000)):
        for r,w in K.windows(seed,phase,off,C["held_roots_each"],initial):
            held.append(dict(raw=r,actual={m:K.actual((r,w),initial,a) for m,a in actors.items()}))
    return dict(seed=seed,case=i,start=begin,archive=archive["seed"],initial=initial.identity,fixed=fixed,
                inherited_fragments=fragments,cycles=life,held=held,final={m:a.state() for m,a in actors.items()})


def tally(z):
    n = K.tally(z)
    for c in z["cycles"]:
        reality = c["arms"][ALL]["observer"]["realised"]
        n["mechanism_checks"] += len(reality)
        n["mechanism_observer_steps"] += sum(r["steps"] for r in reality.values())
    return n


def job(w):
    z = run_case(*w)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return tally(z)


def main():
    assert (H,C["ticks"],C["cycles"]) == (K.H,K.C["ticks"],K.C["cycles"])
    OUT.mkdir()
    (OUT/"data").mkdir()
    pins = json.loads((V281/"run1/start.json").read_bytes())["pins"]
    for f in ("MODEL.md","contract.json","prospective.py","run_prospective.py","test_prospective.py"):
        pins[str(HERE/f)] = K.sha(HERE/f)
    assert all(K.sha(p)==s for p,s in pins.items())
    cohort = [(p,t,z["seed"]) for p,z,t in K.cases()]
    assert len(cohort)==4
    queue = [(i,p,t,j) for i,(p,t,_) in enumerate(cohort) for j in range(C["replicates"])]
    K.put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,
             cohort=[(str(p),t,s) for p,t,s in cohort],queue=[(i,str(p),t,j) for i,p,t,j in queue]))
    n = Counter()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for i, one in enumerate(pool.map(job,queue,chunksize=1),1):
                n.update(one)
                if i%4==0:
                    print(i,"new prospective lives",round(time.perf_counter()-start,3),flush=True)
        steps = sum(v for k,v in n.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(K.sha(p)==s for p,s in pins.items())
        result = dict(exit=0,counts=n,steps=steps,inputs=len(pins),optimizer_steps=0,seconds=time.perf_counter()-start)
        K.put(OUT/"native.json",result)
        print(json.dumps(result),flush=True)
    except BaseException as e:
        K.put(OUT/"error.json",dict(exit=1,exception=repr(e),completed=n))
        raise


if __name__=="__main__":
    main()
