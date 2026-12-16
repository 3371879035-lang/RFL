import os
for vid in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[vid]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,time

import pursuit as W
HERE=Path(__file__).resolve().parent
C=W.C
OUT=HERE/"run1"

def save(p,d):
    with p.open("x",encoding="utf8") as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def task(i):
    seed=C["seed_start"]+i
    z=W.case(seed)
    with gzip.open(OUT/"data"/f"{seed}.json.gz","xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    t=Counter(seeds=1,prefix_attempts=len(z["starts"]),prefix_steps=sum(v["at"] for v in z["starts"]),
        terminal_prefixes=sum(v["terminal"] for v in z["starts"]))
    for key,rows in (("warm",z["warm"]),("prospective",[p for v in z["waves"] for p in v["outcomes"]])):
        t[key+"_pairs"]=len(rows)
        t[key+"_steps"]=sum(e[k]["steps"] for e in rows for k in ("p","q"))
    for k in ("trial","held"):
        t[k+"_rollouts"]=sum(len(e["arms"]) for e in z[k])
        t[k+"_steps"]=sum(v["steps"] for e in z[k] for v in e["arms"].values())
    return t

def main():
    OUT.mkdir();(OUT/"data").mkdir()
    ps=[HERE/n for n in ("MODEL.md","contract.json","pursuit.py","pattern.py","run_study.py","test_study.py")]
    ps += [W.V257/n for n in ("pursuit_lab.py","scope.py")]
    ps += [W.P.KERNEL,*sorted(W.P.MAPS.glob("90*.npz")),*sorted(W.P.MAPS.glob("90*.dist.npy"))]
    pins={str(p):sha(p) for p in ps}
    save(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins))
    st=time.perf_counter();tot=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for n,res in enumerate(pool.map(task,range(C["independent_seeds"]),chunksize=1),1):
            tot.update(res)
            if n%8==0:print(f"{n} seeds: {time.perf_counter()-st:.1f}s",flush=True)
    assert all(sha(Path(k))==v for k,v in pins.items())
    m=C["resource_caps"]
    assert 2*(tot["warm_pairs"]+tot["prospective_pairs"])<=m["paired_rollouts"]
    assert tot["trial_rollouts"]+tot["held_rollouts"]<=m["full_rollouts"]
    assert tot["trial_steps"]+tot["held_steps"]<=m["maximum_full_path_steps"]
    out=dict(exit=0,steps=dict(tot),parameter_updates=0,inputs=len(pins),execution_seconds=time.perf_counter()-st)
    save(OUT/"native.json",out)
    print(json.dumps(out),flush=True)
if __name__=="__main__":main()
