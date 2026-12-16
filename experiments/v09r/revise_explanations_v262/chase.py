"""Apply feedback-grown threshold circuits to the original pursuit action path."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip,hashlib,json,sys,time
from learner import C,ARMS,CHASE_TERMS,label,run
from executor import WholeActor
HERE=Path(__file__).resolve().parent
V261=HERE.parent/"contrast_design_v261"
sys.path.insert(0,str(V261))
import chase261 as P
L=P.L;F=L.F
K=C["chase"];H=K["horizon"]

def fct(q,id=None):
    return dict(id=q["id"] if id is None else id,atoms=q["atoms"],delta=q["delta"],y=q["y"])

def prior_case(i):
    return V261/"run1"/"data"/f'{P.C["seed_start"]+i}.json.gz'

def comparisons(v,w):
    return [int(y)-int(x) for x,y in zip(v["req"],w["req"])]

def case(i):
    seed=K["seed_start"]+i
    v=F.saved(prior_case(i))
    z=dict(seed=seed,eligible=v["eligible"],archive=v["seed"])
    if not v["eligible"]:return z
    if F.BANK is None:F.BANK=F.W.P.W.MapBank(F.W.P.MAPS)
    a,entries=L.load_parent(i);scope=tuple(v["scope"]);word=tuple(v["word"])
    assert v["original"]==a.identity and next(tuple(e["program"]) for e in entries if tuple(e["ctx"])==scope)==word
    old=list(map(fct,v["past"]))
    for w in v["methods"]["top_individual"]["journal"]:
        old += [fct(x["receipt"],"v261/"+x["ticket"]) for x in w["trials"]]
    def collection(phase,slot,odd=False):
        s,n,limit=K[slot]
        return P.collect(seed,a,scope,word,phase,s,n,limit,hold=odd)
    attempts,raw=collection("train","train_prefix")
    menu=[e for _,e in raw.values()]
    paid={}
    def intervention(arm):
        def call(id):
            q=P.probed(id,raw);paid[arm].append(q)
            return fct(q)
        return call
    model={};spec={};controllers={"A":F.make_controller(a,[])}
    for name in ARMS:
        yoke=spec["literal_active"]["journal"] if name=="growth_yoked" else None
        paid[name]=[]
        spec[name],model[name]=run(old,menu,CHASE_TERMS,intervention(name),C["practice"]["chase_pairs"],
                                    name!="literal_active",yoke)
        controllers[name]=WholeActor(a,scope,word,spec[name]["proposal"])
    def natural(region,which,roles,odd):
        start,n=K[which]
        result=[]
        for k in range(n):
            tid=start+k*(2 if odd else 1);root=F.fresh(seed,region,tid)
            runs={m:F.run(root,controllers[m],H)[0] for m in roles}
            result.append(dict(ticket=tid,map=int(root[0].map_id),results=runs))
        return result
    def focal(pool,roles):
        result=[]
        for id,(p,_) in pool.items():
            w=p.a;root=(w.w,w.o,w.recent,w.last)
            runs={m:F.run(root,controllers[m],H-p.at)[0] for m in roles}
            for r in runs.values():r["req"][1]=bool(p.already or r["req"][1])
            result.append(dict(ticket=int(id),map=int(root[0].map_id),at=p.at,picked_prior=p.already,results=runs))
        return result
    val_prefix,val_cases=collection("train","validation_focal")
    val=dict(normal=natural("train","validation_normal",controllers.keys(),False),
             focal=focal(val_cases,controllers.keys()))
    kept={}
    for m in ARMS:
        diffs=[d for v in val.values() for e in v for d in comparisons(e["results"]["A"],e["results"][m])]
        kept[m]=spec[m]["proposal"] is not None and 1 in diffs and -1 not in diffs
        controllers[m+"_kept"]=controllers[m] if kept[m] else controllers["A"]
    held_prefix,held_cases=collection("v262-held-focal","held_focal",True)
    held=dict(normal=natural("v262-held-normal","held_normal",controllers.keys(),True),
              focal=focal(held_cases,controllers.keys()))
    marginal=[]
    views={m:model[m].view() for m in ARMS}
    for id,(_,e) in held_cases.items():
        forecast={m:model[m].forecast(e["atoms"],views[m]) for m in ARMS}
        q=P.probed(id,held_cases)
        marginal.append(dict(expected=forecast,single=q,scope={m:controllers[m].net.at(q["atoms"]) for m in ARMS}))
    return dict(**z,source=a.identity,rep=a.rep,scope=scope,macro=word,past=old,menu=menu,
        methods=spec,practice_raw=paid,practice_prefix=attempts,validation=val,validation_prefix=val_prefix,
        kept=kept,held=held,held_prefix=held_prefix,single_held=marginal,
        actors={m:r.signature for m,r in controllers.items()})

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def obj(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)

def digest(z):
    stats=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return stats
    stats.update(past=len(z["past"]),practice_options=len(z["menu"]))
    for name in ("practice_prefix","validation_prefix","held_prefix"):
        stats[name]=len(z[name])
        stats[name+"_steps"]=sum(len(e["trace"]) for e in z[name])
    for arm,paid in z["practice_raw"].items():
        stats[arm+"_pairs"]=len(paid)
        stats[arm+"_steps"]=sum(x["physical"] for x in paid)
    for mode in ("validation","held"):
        for kind in ("normal","focal"):
            rows=[a for r in z[mode][kind] for a in r["results"].values()]
            stats[mode+"_"+kind+"_runs"]=len(rows)
            stats[mode+"_"+kind+"_steps"]=sum(x["steps"] for x in rows)
    stats.update(held_single_pairs=len(z["single_held"]),held_single_steps=sum(v["single"]["physical"] for v in z["single_held"]))
    return stats

DEST=HERE/"chase_run1"
def file_one(i):
    z=case(i)
    with gzip.open(DEST/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    return digest(z)

def main():
    from datetime import datetime,timezone
    DEST.mkdir();(DEST/"data").mkdir()
    paths=[HERE/k for k in ("MODEL.md","contract.json","learner.py","executor.py","chase.py","test_revision.py")]
    paths+=[prior_case(i) for i in range(K["n"])]
    parent=json.loads((V261/"run1/start.json").read_bytes())["inputs"]
    pins={str(k):sha(k) for k in paths};pins.update({k:sha(Path(k)) for k in parent})
    assert all(pins[k]==v for k,v in parent.items())
    obj(DEST/"start.json",dict(start=datetime.now(timezone.utc).isoformat(),input_sha=pins))
    tally=Counter();start=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=K["workers"]) as pool:
            for j,r in enumerate(pool.map(file_one,range(K["n"]),chunksize=1),1):
                tally.update(r)
                if j%8==0:print(f"{j} genuine clusters in {time.perf_counter()-start:.1f}s",flush=True)
        steps=sum(v for k,v in tally.items() if k.endswith("_steps"))
        assert steps<=K["max_steps"] and all(sha(Path(k))==v for k,v in pins.items())
        done=dict(exit=0,counts=tally,environment_steps=steps,
            optimizer_steps=0,seconds=time.perf_counter()-start,input_files=len(pins))
        obj(DEST/"native.json",done);print(json.dumps(done),flush=True)
    except BaseException as e:
        obj(DEST/"error.json",dict(exit=1,detail=repr(e),finished=tally));raise
if __name__=="__main__":main()
