"""Ask at a real visited state, learn from the complete reply, then test the whole policy."""
from dataclasses import asdict
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PREVIOUS = HERE.parent / "portable_feedback_practice_v284"
sys.path[:0] = [str(REPO/"src"), str(PREVIOUS), str(HERE)]
from rfl_decisions import Book, Contrast, Policy
from rfl_practice import relation
from port import Dispatch

C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"
STYLES = {"opening_directed": (True,True,True), "all_uniform": (False,False,True),
          "all_directed_pooled": (False,True,False), "all_directed": (False,True,True)}


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def saved(event, role, case, ran):
    event.append(dict(kind="run", role=role, case=case, result=ran.result,
                      trace=tuple(asdict(step) for step in ran.trace)))
    return ran


def diff(run, policy):
    """First different action on a common real prefix; predicts no alternate terminal."""
    return next((s.at.t for s in run.trace if policy.action(s.at.t,s.at.x,s.at.base) != s.at.action), None)


def cycle(port, roots, panel, book, incumbent, mode, rng, budget):
    opening, directed, _ = STYLES[mode]
    shadow = book.copy()
    events = []
    prior, tried, touched, touched_early = {}, set(), set(), set()
    rehearsed = 0

    def query_options(points, terminal=None):
        return [(id, s, a, book.assess(s,a,terminal)) for id,s in points
                if not opening or s.t < 2 for a in range(4) if a != s.action]

    def choose(options):
        if not directed:
            # Not an implicit large weight for a long trajectory.
            own = rng.choice(sorted({row[0] for row in options}))
            return rng.choice([it for it in options if it[0] == own])
        largest = max(row[-1][0] for row in options)
        return rng.choice([row for row in options if row[-1][0] == largest])

    def record_question(kind, picked, exposure):
        id, s, other, stats = picked
        events.append(dict(kind="question", role=kind, case=id, point=asdict(s), other=other,
                           forecast=stats, eligible=exposure, already_finished=tuple(prior)))
        return s, other

    def probe(id, site, other, how):
        r = prior[id]
        alt = saved(events, how, id, port.execute(id,incumbent,override=(site.t,other)))
        # We replay from the start and pay for it. No receipt without exact common prefix.
        assert r.trace[:site.t] == alt.trace[:site.t]
        assert r.trace[site.t].at == site and alt.trace[site.t].at.x == site.x
        assert alt.trace[site.t].at.action == other
        fact = Contrast(id,site,other,r.result,alt.result)
        key, old, new = book.admit(fact)
        touched.add(key)
        if site.t < 2:
            shadow.admit(fact)
            touched_early.add(key)
        tried.add(id)
        events.append(dict(kind="pair", role=how, fact=asdict(fact), n=len(book.facts[key]),
                           before=asdict(old) if old else None, after=asdict(new) if new else None))

    def diagnose():
        opts = []
        for id, r in prior.items():
            if r.result != 3 and id not in tried:
                opts.extend(query_options([(id,s.at) for s in r.trace], r.result))
        if not opts:
            return False
        picked = choose(opts)
        s, a = record_question("diagnostic",picked,len(opts))
        probe(picked[0],s,a,"diagnostic")
        return True

    def ordinary(id, planned=None):
        pending = None

        def before(site):
            nonlocal pending
            if planned is not None and planned == site.t:
                opts = query_options(((id,site),))
                pending = record_question("rehearsal",choose(opts),len(opts))

        r = port.execute(id,incumbent,before=before)
        prior[id] = saved(events,"ordinary",id,r)
        if pending is not None:
            probe(id,*pending,"rehearsal")
            return True
        return False

    for id in roots[:budget["early"]]:
        ordinary(id)
    for _ in range(budget["early_diagnostic"]):
        if not diagnose():
            break

    for id in roots[budget["early"]:]:
        if rehearsed < budget["prospective"] and len(tried) < budget["practice"]:
            opts = query_options([(old,st.at) for old,r in prior.items() for st in r.trace])
            old, site, _, _ = choose(opts)
            events.append(dict(kind="plan", case=id, from_case=old, moment=site.t))
            rehearsed += ordinary(id,site.t)
        else:
            ordinary(id)
    while len(tried) < budget["practice"] and diagnose():
        pass

    candidate = book.propose(incumbent,touched)
    without_late = shadow.propose(incumbent,touched_early)
    without_cut = book.propose(incumbent,touched,no_new_partition=True)
    rows = []
    for id in panel:
        r = saved(events,"validation_current",id,port.execute(id,incumbent))
        if candidate != incumbent:
            t = saved(events,"validation_proposal",id,port.execute(id,candidate))
            row = dict(c=r.result,t=t.result,when=diff(t,incumbent),
                       omit_late=diff(t,without_late),omit_partition=diff(t,without_cut))
        else:
            row = dict(c=r.result,t=None,when=None,omit_late=None,omit_partition=None)
        rows.append(dict(case=id,**row))
    gains = [r for r in rows if r["t"] is not None and relation(r["c"],r["t"]) == 1]
    losses = [r for r in rows if r["t"] is not None and r["c"] & ~r["t"]]
    return dict(before=asdict(incumbent),proposal=asdict(candidate),
                without_late=asdict(without_late),without_partition=asdict(without_cut),
                panel=rows,gains=len(gains),losses=len(losses),kept=bool(gains and not losses),
                events=events), candidate


def life(seed):
    port = Dispatch(seed)
    modes = C["arms"]
    active = {a:Policy() for a in modes}
    archive = {a:Book(STYLES[a][2]) for a in modes}
    result = []
    held = {}
    totals = {a:Counter() for a in modes}

    def count(a,events):
        for e in events:
            if e["kind"] == "run":
                totals[a][e["role"]] += 1
                totals[a]["executions"] += 1
                totals[a]["steps"] += len(e["trace"])

    def hold(n):
        groups = {}
        for j, reg in enumerate(C["held_regions"]):
            ids = port.allocate(100000+n*1000+j*100,C["held_each"],reg)
            groups[reg] = {}
            for a in modes:
                e = []
                for id in ids:
                    saved(e,"held",id,port.execute(id,active[a]))
                count(a,e)
                groups[reg][a] = e
        held[n] = groups

    hold(0)
    for i, region in enumerate(C["regions"]):
        roots = port.allocate(1000*i,C["ordinary"],region)
        panel = port.allocate(1000*i+100,C["panel"],region)
        stage = {}
        for a in modes:
            r, c = cycle(port,roots,panel,archive[a],active[a],a,Random(seed*65537+i),C)
            count(a,r["events"])
            totals[a]["kept"] += r["kept"]
            if r["kept"]:
                active[a] = c
            stage[a] = r
        result.append(dict(region=region,arms=stage))
        if i+1 in C["held_rounds"]:
            hold(i+1)
    with (OUT/"data"/f"{seed}.json.gz").open("xb") as f:
        with gzip.open(f,"wt",encoding="utf8",compresslevel=3) as z:
            json.dump(dict(seed=seed,worlds=port.archive(),life=result,held=held,totals=totals,
                           final={a:asdict(x) for a,x in active.items()}),z,separators=(",",":"),allow_nan=False)
    return totals


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    inputs = [HERE/x for x in ("MODEL.md","contract.json","port.py","study.py","test_study.py")]
    inputs += [REPO/"src"/x for x in ("rfl_practice/__init__.py","rfl_decisions/__init__.py")]
    inputs += [PREVIOUS/"dispatch.py", REPO/"src"/"rfl_practice"/"loop.py"]
    pins = {str(p.relative_to(REPO)):digest(p) for p in inputs}
    write(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),contract=C,inputs=pins))
    totals = {a:Counter() for a in C["arms"]}
    begin, code = time.perf_counter(), 1
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for seed, res in zip(C["seeds"],pool.map(life,C["seeds"])):
                for name,q in res.items():
                    totals[name].update(q)
                print(seed,[q["steps"] for q in res.values()],[q["kept"] for q in res.values()],flush=True)
        assert sum(q["steps"] for q in totals.values()) <= C["maximum_steps"]
        assert all(digest(REPO/p) == h for p,h in pins.items())
        code = 0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,parameter_updates=0,
                                  elapsed=time.perf_counter()-begin,
                                  utc=datetime.now(timezone.utc).isoformat(),
                                  inputs_unchanged=all(digest(REPO/p) == h for p,h in pins.items())))


if __name__ == "__main__":
    main()
