"""Fresh matched step allocation, differing only in what the active learner asks for."""
import os
for a in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[a]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import sys,time,hashlib,json,gzip
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import lab260 as L
from evidence import History,evidence_delta,compile_keys,observed_local,portrait,distance
C=json.loads((HERE/"contract.json").read_bytes())
O=HERE/"run1"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,z):
    with p.open("x",encoding="utf8") as f:json.dump(z,f,ensure_ascii=False,indent=2,allow_nan=False)

class Challenge(History):
    def __init__(self,tapes):
        super().__init__(tapes)
        self.short={t["id"]:observed_local(t) for t in tapes}
    def add(self,record):
        super().add(record)
        self.short[record["id"]]=observed_local(record)
    def rank(self,t,depth,active):
        age=t["age"];local=observed_local(t);here=portrait(t,age)
        peers=sorted(self.training_rows(age,depth),
            key=lambda v:(distance(here,v[1])+.75*sum(a!=b for a,b in zip(local,self.short[v[0]])),str(v[0])))[:16]
        pending=[j for j,x in enumerate(evidence_delta(t,age)) if x is None]
        rates={}
        for j in pending:
            incl=[p[3][j] for p in peers if p[2][j] is None]
            n=len(incl)+1
            rates[j]=((sum(w is not None and w!=local[j] for w in incl)+.25)/n,
                      (sum(w is not None and w!=0 for w in incl)+.25)/n,
                      (sum(w is not None for w in incl)+.5)/n)
        j=max(pending,key=lambda k:(rates[k],-k))
        charge=(sum(v[-1] for v in peers)+depth*active)/(len(peers)+1)
        return tuple(a/charge for a in rates[j]),dict(refs=[v[0] for v in peers],focus=j,expect=rates[j],cost=charge)

def choose(starts,order,seed):
    state={k:v.fork() for k,v in starts.items()}
    priority={k:i for i,k in enumerate(order)}
    m=Challenge(L.archive())
    for p in state.values():
        if not p.following():m.add(dict(p.view(seal=True),id=f"current/{seed}/{p.slot}"))
    rest=C["budget"];journal=[]
    while rest:
        opts=[]
        for i,p in state.items():
            c=p.following()
            if not 0<c<=rest:continue
            for d in sorted({min(B,L.H-p.at-p.age,rest//c) for B in (8,24)}):
                score,log=m.rank(p.view(),d,c)
                opts.append((score,-priority[i],-d,p,d,log))
        if not opts:break
        _,_,_,p,d,log=max(opts,key=lambda u:u[:3])
        before=p.age;g,w=p.continuation(d,rest)
        assert 0<g<=d and 0<w<=rest
        rest-=w
        journal.append(dict(case=p.slot,age=before,request=d,actual=g,cost=w,why=log,after=evidence_delta(p.view(),p.age)))
        if not p.following():m.add(dict(p.view(seal=True),id=f"current/{seed}/{p.slot}"))
    return dict(budget=C["budget"],spent=C["budget"]-rest,probes=journal,rows={i:p.view() for i,p in state.items()})

def work(offset):
    if L.F.BANK is None:L.F.BANK=L.F.W.P.W.MapBank(L.F.W.P.MAPS)
    seed=C["seed_start"]+offset
    actor,entries=L.load_parent(offset)
    K={tuple(r["ctx"]):r["program"] for r in entries}
    loc={}
    prefix=[]
    for i in range(C["attempts"]):
        loc_id=C["episode_start"]+i
        r=L.Runner(L.F.fresh(seed,"train",loc_id),actor)
        target=None
        while r.active():
            f=r.frame()
            x=L.F.M.key(actor.rep,f) if f is not None else None
            if x in K:
                target=L.Pair(r,actor,loc_id,x,K[x]);break
            r.act(f)
        prefix.append(dict(id=loc_id,map=int(r.w.map_id),trace=r.trace,obs=f if target else None))
        if target:
            target.continuation(20,40)
            loc[loc_id]=target
    order=np.random.default_rng(np.random.SeedSequence([260751,seed])).permutation(list(loc)).tolist()
    active={"challenge":choose(loc,order,seed),"learned":L.follow("learned",loc,order,seed),"deep":L.follow("deep",loc,order,seed)}
    keys={m:sorted(compile_keys(t["rows"],{i:r["age"] for i,r in t["rows"].items()},m)) for m,t in active.items()}
    oracle={}
    for i,p in loc.items():
        after=p.fork();_,paid=after.continuation(L.H,2*L.H)
        assert not after.following()
        oracle[i]=dict(after.view(),additional=paid)
    start={i:p.view() for i,p in loc.items()}
    result=dict(seed=seed,rep=actor.rep,entries=entries,base=actor.identity,prefix=prefix,shared=start,order=order,methods=active,compiled=keys,oracle=oracle)
    with gzip.open(O/"data"/f"{seed}.json.gz","xt",encoding="utf8",compresslevel=3) as f:json.dump(result,f,separators=(",",":"),allow_nan=False)
    c=Counter(seeds=1,starts=len(prefix),prefix_steps=sum(len(p["trace"]) for p in prefix),
        matched=len(loc),shared_steps=sum(len(t["A"])+len(t["Q"]) for t in start.values()),isolated_steps=sum(t["additional"] for t in oracle.values()))
    for m,v in active.items():
        c[m+"_steps"]=v["spent"];c[m+"_requests"]=len(v["probes"])
    return c

def main():
    O.mkdir();(O/"data").mkdir()
    more=json.loads((ROOT/"run1"/"start.json").read_bytes())["inputs"]
    pins={k:sha(Path(k)) for k in more};assert pins==more
    pins.update({str(HERE/k):sha(HERE/k) for k in ("MODEL.md","contract.json","run.py")})
    put(O/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins))
    t=time.perf_counter();c=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as ex:
        for i,v in enumerate(ex.map(work,range(C["n"]),chunksize=1),1):
            c.update(v)
            if i%8==0:print(f"{i} fresh clusters in {time.perf_counter()-t:.1f}s",flush=True)
    assert all(sha(Path(k))==v for k,v in pins.items())
    steps=sum(v for k,v in c.items() if k.endswith("_steps"))
    assert steps<=C["cap_actual_environment_steps"]
    out=dict(exit=0,counts=c,physical_step_total=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-t)
    put(O/"native.json",out);print(json.dumps(out),flush=True)
if __name__=="__main__":main()
