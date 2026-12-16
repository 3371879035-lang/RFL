"""Operate and challenge newly proposed history-supported behavior in real pursuit worlds."""
import os
for n in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[n]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import gzip,hashlib,json,time
from applicability import C,ARMS,V267,Memory,choose,suggest,plan
from revision import V265,Policy,learn_receipts,dlt

HERE=Path(__file__).resolve().parent;OUT=HERE/"run1";V=tuple(ARMS[:-1])
S=spec_from_file_location("native_engine_for_active_reuse",V267.parent/"continuing_revision_v266"/"engine.py")
G=module_from_spec(S);S.loader.exec_module(G)
E=G.E;F=G.F;L=G.L;W=G.W

def source(i):return V265/"run2/data"/f'{C["source_low"]+i}.json.gz'
def sources():
    output=[]
    for i in range(C["source_count"]):
        e=F.saved(source(i))
        if not e["eligible"]:continue
        t=next((m for m in C["source_order"] if e["kept"][m]),None)
        if t:output.append((i,t))
    return output

def stage(c):
    if c<C["switch_to_new"]:return "original"
    if c<C["return_to_old"]:return "new"
    return "return"

def window(seed,region,off,a,settings,held=False):
    new=region=="new";phase=("v268-held-shift" if held else "v268-shift") if new else "train"
    i=int(new)
    return G.batch(seed,phase,off+i,settings["ordinary"],off+100+i,settings["focal"],settings["attempts"],a,new)
def suite(tasks,initial,ps):
    return [dict(task=r["id"],results={m:G.play((r,world),initial,p) for m,p in ps.items()}) for r,world in tasks]
def accepted(events,m):
    d=[v for e in events for v in dlt(e["results"][m+"/before"]["req"],e["results"][m+"/proposal"]["req"])]
    return 1 in d and -1 not in d

def case(which):
    i,m,rep=which;seed=C["seed_start"]+10*i+rep;old=F.saved(source(i));macro=tuple(old["macro"]);scope=tuple(old["scope"])
    if F.BANK is None:F.BANK=W.P.W.MapBank(W.P.MAPS);E.setup(W.P.W.DIR)
    base,_=L.load_parent(i);initial=E.Actor(base,scope,macro,old["methods"][m]["proposal"])
    assert old["source"]==base.identity and initial.identity==old["actor_id"][m+"_kept"]
    origin=Policy(initial.identity,macro)
    ps={r:origin for r in ARMS};ledgers={r:Memory() for r in V};hist={r:[] for r in V}
    life=[];old_check=None
    for t in range(C["cycles"]):
        state=stage(t);off=57000+1000*t;base_states={m:r.state() for m,r in ps.items()}
        cap,n,f=window(seed,state,off,initial,C["deployment"]);tasks=n+f
        actual=suite(tasks,initial,ps);runtime={x["id"]:v for x,v in tasks}
        if old_check is None:
            for (r,p),j in zip(tasks,actual,strict=True):
                if p is not None:
                    old_check=G.original_check((r,p),initial,origin,j["results"]["kept_frozen"]);break
        practice={};proposals={};fresh={};retrieval={}
        for m in V:
            a=ps[m];led=ledgers[m];body=hist[m];obs=[];trials=[]
            menu=[(r,j["results"][m]) for (r,p),j in zip(tasks,actual,strict=True)
                  if p is not None and not all(j["results"][m]["req"])]
            for k in range(C["deployment"]["diagnoses_per_arm"]):
                if not menu:break
                selection=choose(menu,origin.origin,body+obs,led,m)
                d=selection["chosen"];fit=d["menu"];target=d["id"]
                d0,current=next((r,q) for r,q in menu if r["id"]==target)
                x=runtime[target];assert x is not None and current["actor"]==a.id and len(set(fit))==4
                physical=[dict(cell=0,strategy=fit[0],run=current)]
                for j,s in enumerate(fit[1:],1):
                    f=G.finish(d0,x,initial,s,a.id+f"/actual-test{j}")
                    physical.append(dict(cell=j,strategy=s,run=f))
                packet=dict(id=target,cycle=t,policy=a.id,current=fit[0],atoms=d0["point"]["atoms"],
                            go=d0["point"]["public"]["go"],grid=physical)
                feedback=led.receive(packet,d["expect"])
                trials.append(dict(selection=selection,incident=packet,feedback=feedback))
                obs.extend(learn_receipts(packet,"current",origin.origin,t))
                menu=[(r,p) for r,p in menu if r["id"]!=target]
            body+=obs
            proposals[m],retrieval[m]=suggest(led,body,obs,t,m);fresh[m]=obs;practice[m]=trials
        ref=retrieval["active"]["uncalibrated"] if retrieval["active"]["changed"] else None
        candidates={m:ps[m].rewrite(q) for m,q in proposals.items() if q is not None}
        validate=None;keep={m:False for m in V}
        if candidates or ref is not None:
            capture,n,f=window(seed,state,off+300,initial,C["adoption"])
            acts={}
            for m in V:
                if m in candidates or (m=="active" and ref is not None):acts[m+"/before"]=ps[m]
                if m in candidates:acts[m+"/proposal"]=candidates[m]
            counter=ps["active"].rewrite(ref) if ref is not None else None
            if counter:acts["active/full_shadow"]=counter
            played=suite(n+f,initial,acts)
            for m,p in candidates.items():keep[m]=accepted(played,m)
            validate=dict(capture=capture,played=played,proposed={m:p.state() for m,p in candidates.items()},
                          shadow=counter.state() if counter else None)
        ps.update({m:candidates[m] for m,v in keep.items() if v})
        life.append(dict(cycle=t,stage=state,before=base_states,capture=cap,played=actual,
                         practice=practice,fresh=fresh,proposal=proposals,retrieval=retrieval,
                         validation=validate,kept=keep,after={m:r.state() for m,r in ps.items()}))
    held={}
    for region,off in (("original",66000),("new",67000)):
        cv,n,f=window(seed,region,off,initial,C["held"],True)
        held[region]=dict(capture=cv,played=suite(n+f,initial,ps))
    return dict(seed=seed,source=old["seed"],role=which[1],replicate=rep,
                initial=origin.state(),macro=macro,scope=scope,expression=old["methods"][which[1]]["proposal"],
                wiring=old_check,life=life,held=held,final={m:q.state() for m,q in ps.items()})

def counts(z):
    out=Counter(lives=1)
    if z["wiring"]:out.update(wiring_runs=1,wiring_steps=z["wiring"]["actual"]["steps"])
    def panel(k,cap,played):
        runs=[a for r in played for a in r["results"].values()]
        out.update({k+"_prefix_steps":sum(r["steps"] for t in ("ordinary","searches") for r in cap[t]),
                    k+"_tasks":len(played),k+"_runs":len(runs),k+"_suffix_steps":sum(r["steps"] for r in runs)})
    for unit in z["life"]:
        out["cycles"]+=1;panel("deployment",unit["capture"],unit["played"])
        for m,logs in unit["practice"].items():
            steps=sum(v["run"]["steps"] for o in logs for v in o["incident"]["grid"][1:])
            out.update({m+"_packets":len(logs),m+"_practices":3*len(logs),m+"_practice_steps":steps})
        if unit["validation"]:
            q=unit["validation"];panel("adoption",q["capture"],q["played"])
            if q["shadow"]:out.update(shadow_runs=len(q["played"]),
                  shadow_steps_included=sum(r["results"]["active/full_shadow"]["steps"] for r in q["played"]))
    for q in z["held"].values():panel("held",q["capture"],q["played"])
    return out
def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,z):
    with p.open("x",encoding="utf8") as f:json.dump(z,f,indent=2,allow_nan=False)
def work(q):
    z=case(q)
    with gzip.open(OUT/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)
def main():
    OUT.mkdir();(OUT/"data").mkdir()
    inputs=json.loads((V267/"run1/start.json").read_bytes())["pins"]
    assert all(sha(k)==v for k,v in inputs.items())
    notes=[HERE/m for m in ("MODEL.md","contract.json","applicability.py","experiment.py","test_applicability.py")]
    pins={**inputs,**{str(p):sha(p) for p in notes+[source(i) for i in range(C["source_count"])]}}
    queue=[(i,m,k) for i,m in sources() for k in range(C["replicates"])]
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,queue=queue))
    totals=Counter();st=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,a in enumerate(pool.map(work,queue,chunksize=1),1):
                totals.update(a)
                if j%4==0:print(j,"actual lives",time.perf_counter()-st,flush=True)
        steps=sum(x for k,x in totals.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==v for p,v in pins.items())
        out=dict(exit=0,counts=totals,steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-st)
        put(OUT/"native.json",out);print(json.dumps(out),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),partial=totals));raise
if __name__=="__main__":main()
