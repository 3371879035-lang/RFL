"""Repeated real deployment, experiment, candidate evaluation, and carryforward."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,time
from revision import C,ARMS,V265,Policy,offered,learn_receipts,infer,strategy,plan,dlt,category
from engine import E,L,F,W,batch,play,finish,original_check

HERE=Path(__file__).resolve().parent;OUT=HERE/"run1"
V=tuple(ARMS[:2])

def source(i):return V265/"run2/data"/f"{26561800+i}.json.gz"

def select():
    z=[]
    for i in range(C["source_count"]):
        s=F.saved(source(i))
        if s["eligible"]:
            m=next((m for m in C["source_order"] if s["kept"][m]),None)
            if m:z.append((i,m))
    return z

def suite(tasks,initial,policies):
    return [dict(task=raw["id"],results={m:play((raw,r),initial,p) for m,p in policies.items()}) for raw,r in tasks]

def window(seed,stage,kind,initial,start,focal,settings,held=False):
    return batch(seed,"v266-final" if held else "train",start,settings["ordinary"],
                 focal,settings["focal"],settings["attempts"],initial,held)

def case(q):
    i,selected,rep=q;seed=C["seed_start"]+10*i+rep
    if F.BANK is None:F.BANK=W.P.W.MapBank(W.P.MAPS);E.setup(W.P.W.DIR)
    old=F.saved(source(i));base,_=L.load_parent(i);macro=tuple(old["macro"]);scope=tuple(old["scope"])
    actual=E.Actor(base,scope,macro,old["methods"][selected]["proposal"])
    initial_id=old["actor_id"][selected+"_kept"]
    assert old["source"]==base.identity and initial_id==actual.identity
    origin=Policy(initial_id,macro);actors={m:origin for m in ARMS};hist={m:[] for m in V}
    life=[];wiring=None
    for t in range(C["cycles"]):
        off=30000+t*1000;cfg=C["deployment"]
        bank,normal,focal=window(seed,t,"deploy",actual,off,off+100,cfg)
        tasks=normal+focal
        played=suite(tasks,actual,actors)
        if wiring is None:
            for pair,row in zip(tasks,played,strict=True):
                if pair[1] is not None:
                    wiring=original_check(pair,actual,origin,row["results"]["kept_frozen"]);break
        next_candidates={};tries={};learned={}
        for m in V:
            hist_m=hist[m];events=[];fresh=[];p=actors[m]
            for (record,r),row in zip(tasks,played,strict=True):
                run=row["results"][m]
                if r is None or all(run["req"]):continue
                start=plan(run["chosen"])
                x=record["point"]["atoms"];go=record["point"]["public"]["go"]
                w=offered(x,go,start,origin.origin,hist_m+fresh)
                assert w!=start[0]
                p0,p1=start,strategy(start[0],not start[1]);p2,p3=strategy(w,start[1]),strategy(w,not start[1])
                ids=(p0,p1,p2,p3)
                grid=[dict(cell=0,strategy=p0,run=run)]
                for u,s in enumerate(ids[1:],1):
                    reply=finish(record,r,actual,s,p.id+f"/actual-test{u}")
                    grid.append(dict(cell=u,strategy=s,run=reply))
                z=dict(id=record["id"],cycle=t,current=start,policy=p.id,atoms=x,go=go,grid=grid,
                       signs=[dlt(run["req"],a["run"]["req"]) for a in grid])
                events.append(z);fresh.extend(learn_receipts(z,m,origin.origin,t))
                if len(events)==cfg["diagnoses_per_arm"]:break
            hist_m.extend(fresh)
            prop=infer(hist_m,t);tries[m]=events;learned[m]=fresh;next_candidates[m]=prop
        val=None;keep={m:False for m in V};novel={}
        if any(next_candidates.values()):
            vc,n,g=window(seed,t,"validate",actual,off+300,off+400,C["adoption"])
            proposals={}
            for m,z in next_candidates.items():
                if z is not None:
                    novel[m]=actors[m].rewrite(z)
                    proposals[m+"/before"]=actors[m];proposals[m+"/proposal"]=novel[m]
            vg=suite(n+g,actual,proposals)
            for m in novel:
                d=[a for row in vg for a in dlt(row["results"][m+"/before"]["req"],row["results"][m+"/proposal"]["req"])]
                keep[m]=1 in d and -1 not in d
            val=dict(capture=vc,played=vg,proposed={m:p.state() for m,p in novel.items()})
        start={m:p.state() for m,p in actors.items()}
        actors.update({m:novel[m] for m,p in keep.items() if p})
        life.append(dict(cycle=t,before=start,capture=bank,played=played,practice=tries,learned=learned,
                         hypothesis=next_candidates,validation=val,kept=keep,after={m:p.state() for m,p in actors.items()}))
    hc,n,f=window(seed,0,"held",actual,38401,38601,C["held"],True)
    held=dict(capture=hc,played=suite(n+f,actual,actors))
    return dict(seed=seed,source=old["seed"],selected=selected,replicate=rep,initial=origin.state(),
                initial_expr=old["methods"][selected]["proposal"],macro=macro,scope=scope,wiring=wiring,
                life=life,held=held,final={m:p.state() for m,p in actors.items()})

def counts(z):
    result=Counter(lives=1)
    wire=z["wiring"]
    if wire:result.update(native_comparisons=1,native_comparison_steps=wire["actual"]["steps"])
    def panel(where,c,plays):
        result.update({where+"_prefix_steps":sum(x["steps"] for key in ("ordinary","searches") for x in c[key]),
                       where+"_suffix_steps":sum(e["steps"] for r in plays for e in r["results"].values()),
                       where+"_tasks":len(plays),where+"_role_runs":sum(len(r["results"]) for r in plays)})
    for t in z["life"]:
        result["cycles"]+=1;panel("deployment",t["capture"],t["played"])
        for m,rows in t["practice"].items():
            result.update({m+"_diagnoses":len(rows),m+"_practice_runs":sum(len(r["grid"])-1 for r in rows),
                 m+"_practice_steps":sum(g["run"]["steps"] for r in rows for g in r["grid"][1:])})
        if t["validation"]:
            a=t["validation"];panel("validation",a["capture"],a["played"])
    panel("held",z["held"]["capture"],z["held"]["played"])
    return result

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,indent=2,allow_nan=False)
def work(q):
    z=case(q)
    with gzip.open(OUT/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)
def main():
    OUT.mkdir();(OUT/"data").mkdir()
    old=json.loads((V265/"run2/start.json").read_bytes())["inputs"]
    assert all(sha(p)==h for p,h in old.items())
    pins={**old,**{str(p):sha(p) for p in [HERE/n for n in
        ("MODEL.md","contract.json","revision.py","engine.py","experiment.py","test_revision.py")]+
        [source(i) for i in range(C["source_count"])]}}
    sources=select();schedule=[(i,m,k) for i,m in sources for k in range(C["replicates"])]
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,sources=sources,schedule=schedule))
    s=Counter();t=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for i,stat in enumerate(pool.map(work,schedule,chunksize=1),1):
                s.update(stat)
                if i%4==0:print(i,"genuine repeated lineages",time.perf_counter()-t,flush=True)
        steps=sum(v for k,v in s.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==h for p,h in pins.items())
        q=dict(exit=0,counts=s,steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-t)
        put(OUT/"native.json",q);print(json.dumps(q),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),partial=s));raise
if __name__=="__main__":main()
