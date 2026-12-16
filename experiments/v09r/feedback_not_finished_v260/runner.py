import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import time,json,gzip,hashlib
import lab260 as L

HERE=Path(__file__).resolve().parent
D=HERE/"run1"
C=L.C

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def put(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)

def work(i):
    z=L.case(i)
    with gzip.open(D/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    c=Counter(seeds=1,ordinary_prefixes=len(z["prefix"]),ordinary_prefix_steps=sum(e["step_count"] for e in z["prefix"]),
              shared_matches=len(z["shared"]),shared_short_steps=sum(len(x["A"])+len(x["Q"]) for x in z["shared"].values()))
    assert len(z["shared"])==sum(x["matched"] for x in z["prefix"])
    for n,s in z["methods"].items():
        c[n+"_steps"]=s["spent"];c[n+"_requests"]=len(s["probes"])
        assert c[n+"_steps"]==sum(x["cost"] for x in s["probes"])
    c["isolated_endpoint_steps"]=sum(v["additional_steps"] for v in z["oracle"].values())
    for lead in ("validation","held"):
        c[lead+"_steps"]=sum(v["steps"] for e in z[lead] for v in e["out"].values())
        c[lead+"_rollouts"]=sum(len(e["out"]) for e in z[lead])
    return c

def main():
    D.mkdir();(D/"data").mkdir()
    files=[HERE/name for name in ("MODEL.md","contract.json","evidence.py","lab260.py","runner.py","test_model.py")]
    p=L.OLD/"followup"/"run1"/"start.json"
    parent=json.loads(p.read_bytes())["inputs"]
    files.extend(Path(s) for s in parent)
    source_paths=sorted((L.OLD/"followup"/"run1"/"data").glob("*.gz"))
    files.extend(source_paths)
    pins={str(f):sha(f) for f in files}
    assert all(pins[n]==v for n,v in parent.items())
    put(D/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins,
                              actual_archive_count=len(source_paths),learned_parameters=0))
    t=time.perf_counter();x=Counter()
    with ProcessPoolExecutor(max_workers=C["resources"]["workers"]) as pool:
        for j,w in enumerate(pool.map(work,range(C["n"]),chunksize=1),1):
            x.update(w)
            if j%8==0:print(f"{j} fresh seed clusters, {time.perf_counter()-t:.1f}s",flush=True)
    assert all(sha(Path(p))==v for p,v in pins.items())
    total=sum(n for k,n in x.items() if k.endswith("_steps"))
    assert total<=C["resources"]["maximum_actual_environment_steps"]
    out=dict(exit=0,counts=x,physical_env_steps=total,source_inputs=len(pins),optimizer_steps=0,
             runtime_seconds=time.perf_counter()-t)
    put(D/"native.json",out);print(json.dumps(out),flush=True)
if __name__=="__main__":main()
