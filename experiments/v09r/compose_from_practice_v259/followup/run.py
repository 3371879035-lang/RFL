"""Fresh whole-program feedback, one-activation contrast, and executable clause revision."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[v]="1"
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import fieldrun as F
from compose import task_delta,mark
C=json.loads((HERE/"contract.json").read_bytes())
O=HERE/"run1"
H=C["horizon"]

def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def put(p,z):
    with p.open("x",encoding="utf8") as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)

class First:
    def __init__(self,q):
        self.q=q;self.base=q.base;self.entries=q.entries;self.used=False
        self.signature=(hashlib.sha256((q.signature+"/only-first").encode("ascii")).hexdigest()
                        if self.entries else q.signature)
    def get(self,k):
        if self.used:return ()
        v=self.q.get(k)
        if v:self.used=True
        return v

def path_effect(x,t):
    if t+20>H:return None
    part=x["trace"][t:t+20]
    assert part
    return [not part[-1][-2] and (len(part)==20 or part[-1][-1]),any(q[3]>0 for q in part)]

def native(i):
    if F.BANK is None:F.BANK=F.W.P.W.MapBank(F.W.P.MAPS)
    seed=C["seed_start"]+i
    p=ROOT/"run1"/"data"/f'{F.C["new_seed_start"]+i}.json.gz'
    prev=F.saved(p)
    base,_=F.restore(i)
    group=prev["policies"]["compose"]
    A=F.make_controller(base,[]);Q=F.make_controller(base,group)
    assert A.signature==prev["base"] and Q.signature==prev["actors"]["compose"]
    compiled={tuple(x["ctx"]):x for x in group}
    def reduced(remove):
        return F.make_controller(base,[r for k,r in compiled.items() if k not in remove])
    freq=Counter();counts=defaultdict(list);diagnostic=[]
    e0=C["diagnostic"]
    for j in range(e0["episodes"]):
        e=e0["training_start"]+j
        s=F.fresh(seed,"train",e)
        first=First(Q)
        a,b,b1=(F.run(s,k,H)[0] for k in (A,Q,first))
        if b["edits"]:
            assert b1["edits"]==b["edits"][:1] and b1["trace"][:b["edits"][0]["t"]]==a["trace"][:b["edits"][0]["t"]]
        weakened=task_delta(a,b)
        row=dict(id=e,map=int(s[0].map_id),ordinary=a,repeated=b,first_only=b1,minus=None,local=None)
        diagnostic.append(row)
        if b["edits"]:
            t=b["edits"][0]["t"]
            r,w=path_effect(a,t),path_effect(b1,t)
            row["local"]=None if r is None else [r,w]
        if -1 not in weakened:continue
        used={tuple(q["ctx"]):q["t"] for q in b["edits"]}
        assert used
        freq.update(used.keys())
        k=min(used,key=lambda x:(len(counts[x]),-freq[x],-used[x],x))
        minus=F.run(s,reduced({k}),H)[0]
        r=task_delta(b,minus)
        counts[k].append((e,mark(r)))
        row["minus"]=dict(omit=k,delta=r,actual=minus)
    supported=[k for k in sorted(counts) if any(v>0 for e,v in counts[k]) and not any(v<0 for e,v in counts[k])]
    exposed=sorted(freq,key=lambda k:(-freq[k],k))[:len(supported)]
    obj={"baseline":A,"repeated":Q,"factual":reduced(supported),"exposure":reduced(exposed)}
    def panel(phase,n,idx,roles,hold):
        result=[]
        for j in range(n):
            e=idx+(2*j if hold else j)
            s=F.fresh(seed,phase,e)
            result.append(dict(id=e,map=int(s[0].map_id),out={k:F.run(s,obj[k],H)[0] for k in roles}))
        return result
    c=C["validation"]
    val=panel("train",c["episodes"],c["train_start"],c["roles"],False)
    keep={}
    for a in ("factual","exposure"):
        flags=[v for e in val for v in task_delta(e["out"]["baseline"],e["out"][a])]
        keep[a]=1 in flags and -1 not in flags
        obj[a+"_retained"]=obj[a] if keep[a] else A
    hold=panel("v259-independent-scope-report",c["held"],c["held_start"],c["held_roles"],True)
    out=dict(seed=seed,source=p.name,source_sha=digest(p),base=A.signature,original=Q.signature,
        entries=group,feedback=diagnostic,kept=keep,actors={k:v.signature for k,v in obj.items()},
        revisions=dict(factual=supported,exposure=exposed),validation=val,held=hold)
    with gzip.open(O/"data"/f"{seed}.json.gz","xt",encoding="utf8",compresslevel=3) as f:
        json.dump(out,f,separators=(",",":"),allow_nan=False)
    counts=Counter(seeds=1)
    for e in diagnostic:
        for k in ("ordinary","repeated","first_only"):
            counts["trajectory_"+k]+=1;counts["steps_"+k]+=e[k]["steps"]
        if e["minus"]:
            counts["trajectory_subtract"]+=1;counts["steps_subtract"]+=e["minus"]["actual"]["steps"]
    for label,result in (("validation",val),("held",hold)):
        for e in result:
            counts["trajectory_"+label]+=len(e["out"]);counts["steps_"+label]+=sum(x["steps"] for x in e["out"].values())
    return counts

def main():
    O.mkdir();(O/"data").mkdir()
    inputp=[HERE/"MODEL.md",HERE/"contract.json",HERE/"run.py"]
    meta=json.loads((ROOT/"run1"/"start.json").read_bytes())["inputs"]
    inputp += [Path(p) for p in meta]
    inputp += sorted((ROOT/"run1"/"data").glob("*.gz"))
    started={str(p):digest(p) for p in inputp}
    assert all(started[k]==v for k,v in meta.items())
    put(O/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=started))
    start=time.perf_counter();c=Counter()
    with ProcessPoolExecutor(max_workers=C["resource_caps"]["workers"]) as ex:
        for i,v in enumerate(ex.map(native,range(C["n"]),chunksize=1),1):
            c.update(v)
            if i%8==0:print(f"{i} fresh paired seeds: {time.perf_counter()-start:.1f}s",flush=True)
    assert all(digest(Path(k))==v for k,v in started.items())
    cap=C["resource_caps"]
    assert sum(v for k,v in c.items() if k.startswith("trajectory"))<=cap["max_episodes"]
    assert sum(v for k,v in c.items() if k.startswith("steps"))<=cap["max_steps"]
    info=dict(exit=0,counts=c,parameters_updated=0,inputs=len(started),seconds=time.perf_counter()-start)
    put(O/"native.json",info);print(json.dumps(info))
if __name__=="__main__":main()
