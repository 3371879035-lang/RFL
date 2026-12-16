import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[name]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,time
import fieldrun as F

HERE=Path(__file__).resolve().parent
OUT=HERE/"run1"
C=F.C

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def put(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)

def one(i):
    z=F.case(i);p0,p1=F.file_for(i)
    z["input"]={"base_cases":p0.name,"base_sha":sha(p0),"aligned_cases":p1.name,"aligned_sha":sha(p1)}
    with gzip.open(OUT/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    normal=[p["ordinary"] for p in z["events"]]
    source=[p["diagnosis"] for p in z["events"] if p["diagnosis"]]
    paired=[v[k] for p in source for a in p["arms"].values() for v in a for k in ("full","head")]
    common=[p[q] for p in source for q in ("anchor","scout")]
    proof=[v for p in z["validation"] for v in p["out"].values()]
    held=[v for p in z["held"] for v in p["out"].values()]
    c=Counter(seeds=1,ordinary_captures=len(source))
    for role,rows in (("ordinary",normal),("shared",common),("candidate_head",paired),("trial",proof),("held",held)):
        c[role+"_rollouts"]=len(rows);c[role+"_steps"]=sum(x["steps"] for x in rows)
    return c

def main():
    OUT.mkdir();(OUT/"data").mkdir()
    paths=[HERE/k for k in ("MODEL.md","contract.json","compose.py","fieldrun.py","run_study.py","test_study.py")]
    paths += [F.V258/k for k in ("pursuit.py","pattern.py","contract.json")]
    paths += [F.W.V257/k for k in ("pursuit_lab.py","scope.py")]
    paths += [F.W.P.KERNEL,*sorted(F.W.P.MAPS.glob("90*.npz")),*sorted(F.W.P.MAPS.glob("90*.dist.npy"))]
    for i in range(C["base_seeds"]):paths.extend(F.file_for(i))
    pins={str(p):sha(p) for p in paths}
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins,optimizer_steps=0))
    start=time.perf_counter();tot=Counter()
    with ProcessPoolExecutor(max_workers=C["resources"]["workers"]) as ex:
        for i,v in enumerate(ex.map(one,range(C["base_seeds"]),chunksize=1),1):
            tot.update(v)
            if i%8==0:print(f"{i} fresh seeds, {time.perf_counter()-start:.1f}s",flush=True)
    assert all(sha(Path(p))==s for p,s in pins.items())
    assert sum(v for k,v in tot.items() if k.endswith("_steps"))<=C["resources"]["max_steps"]
    assert sum(v for k,v in tot.items() if k.endswith("_rollouts"))<=C["resources"]["max_rollouts"]
    z=dict(exit=0,counts=tot,input_count=len(pins),optimizer_steps=0,runtime=time.perf_counter()-start)
    put(OUT/"native.json",z);print(json.dumps(z),flush=True)
if __name__=="__main__":main()
