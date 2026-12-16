"""Purchase experiments before outcomes, while keeping full tested adoption independent."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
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
V282 = HERE.parent/"prospective_application_v282"
sys.path.insert(0,str(V282))
import run_prospective as P
import rehearsal as F

K,R = P.K,P.R
C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"
ARMS = C["arms"]
FAILURE, RANDOM, ACTIVE = ARMS
H = C["horizon"]


def program(lab, memory, current, stage):
    rules = F.claims(lab,stage)
    return rules, P.build(P.ALL,current,rules,lab,memory)


def exercise(mode, pool, initial, active, lab, mem, stage, rng):
    own, questions, journal = {}, [], []
    used = set()

    def ordinary(raw, w):
        k = raw["id"]
        assert k not in own
        r = K.actual((raw,w),initial,active)
        own[k] = r
        point = raw["point"]
        mem.observe(point,r)
        lab.archive_ordinary(point["public"] if point else None,r,f"ordinary/{k}")

    def execute(kind, raw, w, a, b, how, prompt, meta, pos, offers):
        k = raw["id"]
        report = K.actual((raw,w),initial,active,b)
        identity = f'{kind}/{k}'
        fact, branch = lab.observe(identity,stage,raw["point"]["atoms"],a,b,
                                   (own[k]["req"],report["req"]),prompt,"practice")
        lab.archive_ordinary(raw["point"]["public"],report,identity)
        used.add(k)
        questions.append(dict(kind=kind,task=k,how=how,choice=pos,options=offers,forecast=prompt,
                              estimate=meta,fact=fact,opened=branch,alternate=report))
        journal.append((kind,k))

    def diagnosed():
        revealed = [(p,w) for p,w in pool if p["id"] in own]
        trial = R.nominate(lab,R.CONDITIONED,revealed,own,used,rng)
        if trial is None:
            return False
        (raw,w,a,b,how), prompt, offers, pos, meta = trial
        execute("diagnostic",raw,w,a,b,how,prompt,meta,pos,offers)
        return True

    for raw,w in pool[:C["early"]]:
        ordinary(raw,w)
        journal.append(("ordinary",raw["id"]))
    for _ in range(C["early_diagnostic"]):
        if not diagnosed():
            break

    if mode != FAILURE:
        for _ in range(C["prospective_cap"]):
            if len(questions) == C["questions"]:
                break
            fresh = [(p,w) for p,w in pool[C["early"]:] if p["id"] not in own]
            trial = F.nominate(lab,mem,active,fresh,mode==ACTIVE,rng,H)
            if trial is None:
                break
            (raw,w,prescription), pos, offers, meta = trial
            a,b = prescription["a"],prescription["b"]
            prompt = lab.forecast(raw["point"]["atoms"],a,b,H-raw["at"])
            meta["known_regular_outcomes"] = tuple(own)
            # Both programmes and the question are decided before either suffix is executed.
            ordinary(raw,w)
            execute("precommit",raw,w,a,b,prescription["support"],prompt,meta,pos,offers)

    for raw,w in pool[C["early"]:]:
        if raw["id"] not in own:
            ordinary(raw,w)
            journal.append(("ordinary",raw["id"]))
    while len(questions) < C["questions"] and diagnosed():
        pass
    return dict(ordinary=own,questions=questions,journal=journal)


def run_case(i, path, begin, rep):
    z = K.read(path)
    seed = C["seed_start"]+10*i+rep
    parent = z["origin"]
    source = next(r for r in K.origins() if r["seed"]==parent["seed"] and r["cycle"]==parent["cycle"])
    base,_ = K.L.load_parent(source["source"]-26561800)
    if K.F.BANK is None:
        K.F.BANK = K.W.P.W.MapBank(K.W.P.MAPS)
        K.E.setup(K.W.P.W.DIR)
    initial = K.E.Actor(base,tuple(source["scope"]),tuple(source["macro"]),source["original_rule"])
    assert initial.identity==source["before"]["root"]
    head,_, inherited = K.restore(source,begin,z)
    fixed = tuple(map(K.prog,head.pair))
    fragments = K.inherited_words(z,begin)
    actors = {m:K.Live(inherited) for m in ARMS}
    models = {m:K.Feedback(fixed,fragments) for m in ARMS}
    experience = {m:P.Experience() for m in ARMS}
    rng = Random(seed)
    first = z["life"][begin]["layout"]
    second = "old" if first=="shift" else "shift"
    history = []
    for stage,phase in enumerate((first,second,second,first)):
        off = 361000+3000*stage
        roots = K.windows(seed,phase,off,C["practice_roots"],initial)
        panel = K.windows(seed,phase,off+1000,C["validation_roots"],initial)
        roles = {}
        for m in ARMS:
            old, lab, mem = actors[m],models[m],experience[m]
            practice = exercise(m,roots,initial,old,lab,mem,stage,rng)
            rules, new = program(lab,mem,old,stage)
            val = K.validation(panel,initial,stage,old,new,lab)
            if val["kept"]:
                actors[m] = new
            roles[m] = dict(practice=practice,rules=rules,current=old.state(),candidate=new.state(),
                            validation=val,logs_after=lab.logs[:])
        history.append(dict(cycle=stage,region=phase,roots=[r for r,_ in roots],arms=roles,
                            validation_roots=[r for r,_ in panel]))
    held = []
    for phase,off in (("old",373000),("shift",374000)):
        for raw,w in K.windows(seed,phase,off,C["held_roots_each"],initial):
            held.append(dict(raw=raw,actual={m:K.actual((raw,w),initial,a) for m,a in actors.items()}))
    return dict(seed=seed,case=i,start=begin,archive=z["seed"],initial=initial.identity,fixed=fixed,
                inherited_fragments=fragments,cycles=history,held=held,final={m:a.state() for m,a in actors.items()})


def tally(z):
    n = K.tally(z)
    for c in z["cycles"]:
        for m,r in c["arms"].items():
            n[m+"_precommitted"]+=sum(q["kind"]=="precommit" for q in r["practice"]["questions"])
    return n


def execute(w):
    z = run_case(*w)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return tally(z)


def main():
    assert (H,C["ticks"],C["cycles"])==(K.H,K.C["ticks"],K.C["cycles"])
    OUT.mkdir()
    (OUT/"data").mkdir()
    pins = json.loads((V282/"run1/start.json").read_bytes())["pins"]
    for f in ("MODEL.md","contract.json","rehearsal.py","study_rehearsal.py","test_rehearsal.py"):
        pins[str(HERE/f)] = K.sha(HERE/f)
    assert all(K.sha(p)==s for p,s in pins.items())
    cohort = [(p,t,z["seed"]) for p,z,t in K.cases()]
    assert len(cohort)==4
    queue = [(i,p,t,j) for i,(p,t,_) in enumerate(cohort) for j in range(C["replicates"])]
    K.put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,
             cohort=[(str(p),t,s) for p,t,s in cohort],queue=[(i,str(p),t,j) for i,p,t,j in queue]))
    result = Counter()
    start = time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for i,v in enumerate(pool.map(execute,queue,chunksize=1),1):
                result.update(v)
                if i%4==0:
                    print(i,"new rehearsal lives",round(time.perf_counter()-start,3),flush=True)
        steps = sum(v for k,v in result.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(K.sha(p)==s for p,s in pins.items())
        row = dict(exit=0,counts=result,steps=steps,optimizer_steps=0,inputs=len(pins),
                   seconds=time.perf_counter()-start)
        K.put(OUT/"native.json",row)
        print(json.dumps(row),flush=True)
    except BaseException as e:
        K.put(OUT/"error.json",dict(exit=1,exception=repr(e),completed=result))
        raise


if __name__=="__main__":
    main()
