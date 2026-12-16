import os
for n in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[n]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,time
import chase261 as W

C=W.C;HERE=Path(__file__).resolve().parent;D=HERE/"run1"
def put(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def record(i):
    z=W.case(i)
    with gzip.open(D/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    c=Counter(clusters=1,eligible=int(z["eligible"]),actual_old_facts=len(z["past"]))
    if not z["eligible"]:return c
    c.update(train_prefix_steps=sum(len(p["trace"]) for p in z["planned_prefixes"]),
             prefix_count=len(z["planned_prefixes"]),train_cases=len(z["public_tickets"]),
             held_prefix_steps=sum(len(p["trace"]) for p in z["held_probe_prefixes"]),
             held_probe_count=len(z["held_probes"]),held_probe_steps=sum(a["witness"]["physical"] for a in z["held_probes"]))
    for m,a in z["methods"].items():
        rows=[t for v in a["journal"] for t in v["trials"]]
        c[m+"_pairs"]=len(rows);c[m+"_steps"]=sum(t["receipt"]["physical"] for t in rows)
    for branch in ("validation","held"):
        rows=[x for f in z[branch] for x in f["result"].values()]
        c[branch+"_rollouts"]=len(rows);c[branch+"_steps"]=sum(t["steps"] for t in rows)
    return c
def main():
    D.mkdir();(D/"data").mkdir()
    p0=W.PREV/"challenge"/"run1"/"start.json"
    old=json.loads(p0.read_bytes())["inputs"]
    files=[HERE/f for f in ("MODEL.md","contract.json","design.py","chase261.py","run_chase.py","test_design.py")]
    files.extend(Path(q) for q in old)
    for i in range(C["n"]):files.extend(W.previous(i))
    pins={str(p):sha(p) for p in files}
    assert all(pins[q]==v for q,v in old.items())
    put(D/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins))
    s=time.perf_counter();c=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as ex:
        for i,v in enumerate(ex.map(record,range(C["n"]),chunksize=1),1):
            c.update(v)
            if i%8==0:print(f"{i} fresh base clusters {time.perf_counter()-s:.1f}s",flush=True)
    assert all(sha(Path(k))==v for k,v in pins.items())
    st=sum(v for k,v in c.items() if k.endswith("_steps"))
    assert st<=C["cap_actual_env_steps"]
    t=dict(exit=0,counts=c,env_steps=st,files=len(pins),optimizer_steps=0,seconds=time.perf_counter()-s)
    put(D/"native.json",t);print(json.dumps(t),flush=True)
if __name__=="__main__":main()
