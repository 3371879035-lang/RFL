"""On-policy repeated practice with two factual memory representations."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import gzip,hashlib,json,time
from memory import C,ARMS,V266,Ledger,infer_cycle
from revision import V265,Policy,offered,learn_receipts,strategy,plan,dlt

S=spec_from_file_location("engine_v266_for_relation_memory",V266/"engine.py")
G=module_from_spec(S);S.loader.exec_module(G)
E=G.E;L=G.L;F=G.F;W=G.W
HERE=Path(__file__).resolve().parent;OUT=HERE/"run1"
V=tuple(ARMS[:2])

def source(i):return V265/"run2/data"/f'{C["source_low"]+i}.json.gz'
def selections():
    z=[]
    for i in range(C["source_count"]):
        s=F.saved(source(i))
        if not s["eligible"]:continue
        win=next((m for m in C["source_order"] if s["kept"][m]),None)
        if win:z.append((i,win))
    return z

def suite(tasks,initial,policies):
    return [dict(task=r["id"],results={m:G.play((r,p),initial,v) for m,v in policies.items()}) for r,p in tasks]

def window(seed,phase,start,focal,initial,cfg,shift=False):
    bias=int(shift)
    return G.batch(seed,phase,start+bias,cfg["ordinary"],focal+bias,cfg["focal"],cfg["attempts"],initial,shift)

def case(q):
    i,pick,rep=q;seed=C["seed_start"]+10*i+rep
    if F.BANK is None:F.BANK=W.P.W.MapBank(W.P.MAPS);E.setup(W.P.W.DIR)
    prev=F.saved(source(i));base,_=L.load_parent(i)
    macro=tuple(prev["macro"]);scope=tuple(prev["scope"]);expression=prev["methods"][pick]["proposal"]
    initial=E.Actor(base,scope,macro,expression);root=prev["actor_id"][pick+"_kept"]
    assert prev["source"]==base.identity and root==initial.identity
    origin=Policy(root,macro);actors={m:origin for m in ARMS};memory={m:Ledger() for m in V};hist={m:[] for m in V}
    wiring=None;life=[]
    for c in range(C["cycles"]):
        off=42000+c*1000;shift=c>=C["change_cycle"];phase="v267-shift" if shift else "train"
        snap={m:a.state() for m,a in actors.items()}
        windowed,ordinary,focal=window(seed,phase,off,off+100,initial,C["deployment"],shift)
        combined=ordinary+focal;played=suite(combined,initial,actors)
        if wiring is None:
            for q,r in zip(combined,played,strict=True):
                if q[1] is not None:
                    wiring=G.original_check(q,initial,origin,r["results"]["kept_frozen"]);break
        prop={};reason={};new={};practice={}
        for m in V:
            h=hist[m];ledger=memory[m];p=actors[m];fresh=[];events=[]
            for (r,v),row in zip(combined,played,strict=True):
                current=row["results"][m]
                if v is None or all(current["req"]):continue
                s=plan(current["chosen"]);a=r["point"]["atoms"];go=r["point"]["public"]["go"]
                alt=offered(a,go,s,origin.origin,h+fresh);assert alt!=s[0]
                menu=(s,strategy(s[0],not s[1]),strategy(alt,s[1]),strategy(alt,not s[1]))
                grid=[dict(cell=0,strategy=s,run=current)]
                for u,e in enumerate(menu[1:],1):
                    grid.append(dict(cell=u,strategy=e,run=G.finish(r,v,initial,e,p.id+f"/actual-test{u}")))
                z=dict(id=r["id"],cycle=c,policy=p.id,current=s,atoms=a,go=go,grid=grid,
                       signs=[dlt(current["req"],a["run"]["req"]) for a in grid])
                ledger.deposit(z);events.append(z)
                fresh+=learn_receipts(z,"current",origin.origin,c)
                if len(events)>=C["deployment"]["diagnoses_per_arm"]:break
            h+=fresh
            prop[m],reason[m]=infer_cycle(ledger,h,fresh,c,m);new[m]=fresh;practice[m]=events
        shadow=reason["relations"]["forward"] if reason["relations"]["changed"] else None
        candidates={m:actors[m].rewrite(z) for m,z in prop.items() if z is not None}
        vbank=None;kept={m:False for m in V}
        if candidates or shadow is not None:
            cap,n,f=window(seed,phase,off+300,off+400,initial,C["adoption"],shift)
            q={}
            for m in V:
                if m in candidates or (m=="relations" and shadow is not None):q[m+"/before"]=actors[m]
                if m in candidates:q[m+"/proposal"]=candidates[m]
            if shadow is not None:q["relations/forward_shadow"]=actors["relations"].rewrite(shadow)
            check=suite(n+f,initial,q)
            for m in candidates:
                d=[v for u in check for v in dlt(u["results"][m+"/before"]["req"],u["results"][m+"/proposal"]["req"])]
                kept[m]=1 in d and -1 not in d
            vbank=dict(capture=cap,played=check,proposed={m:a.state() for m,a in candidates.items()},
                       shadow=q["relations/forward_shadow"].state() if shadow is not None else None)
        actors.update({m:candidates[m] for m,k in kept.items() if k})
        life.append(dict(cycle=c,stage="shifted" if shift else "original",before=snap,capture=windowed,played=played,
            practice=practice,new=new,proposal=prop,retrieval=reason,validation=vbank,kept=kept,
            after={m:a.state() for m,a in actors.items()}))
    held={}
    for region,phase,off,shift in (("original","train",52000,False),("shifted","v267-final",53000,True)):
        d,n,f=window(seed,phase,off,off+100,initial,C["held"],shift)
        held[region]=dict(capture=d,played=suite(n+f,initial,actors))
    return dict(seed=seed,source=prev["seed"],selected=pick,replicate=rep,initial=origin.state(),
                macro=macro,scope=scope,expression=expression,life=life,wiring=wiring,held=held,
                final={m:a.state() for m,a in actors.items()})

def counts(z):
    c=Counter(lives=1)
    w=z["wiring"]
    if w:c.update(native_comparisons=1,native_comparison_steps=w["actual"]["steps"])
    def panel(k,p,rows):
        played=[v for r in rows for v in r["results"].values()]
        c.update({k+"_prefix_steps":sum(r["steps"] for s in ("ordinary","searches") for r in p[s]),
                  k+"_tasks":len(rows),k+"_runs":len(played),k+"_suffix_steps":sum(t["steps"] for t in played)})
    for q in z["life"]:
        c["cycles"]+=1;panel("deployment",q["capture"],q["played"])
        for m,events in q["practice"].items():
            xs=[r["run"] for e in events for r in e["grid"][1:]]
            c.update({m+"_diagnoses":len(events),m+"_practice_runs":len(xs),
                      m+"_practice_steps":sum(v["steps"] for v in xs)})
        if q["validation"]:
            v=q["validation"];panel("validation",v["capture"],v["played"])
            if v["shadow"]:
                c["shadow_runs"]+=len(v["played"])
                # Steps included already in validation_suffix_steps, not added again.
                c["shadow_steps_included"]=c.get("shadow_steps_included",0)+sum(
                    r["results"]["relations/forward_shadow"]["steps"] for r in v["played"])
    for r in z["held"].values():panel("held",r["capture"],r["played"])
    return c

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def obj(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,indent=2,allow_nan=False)
def work(q):
    z=case(q)
    with gzip.open(OUT/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)
def main():
    OUT.mkdir();(OUT/"data").mkdir()
    prior=json.loads((V266/"run1/start.json").read_bytes())["pins"]
    assert all(sha(p)==h for p,h in prior.items())
    paths=[HERE/n for n in ("MODEL.md","contract.json","memory.py","experiment.py","test_memory.py")]
    paths += [V266/"effect_memory.py",*(source(i) for i in range(C["source_count"]))]
    pins={**prior,**{str(p):sha(p) for p in paths}}
    queue=[(i,m,rep) for i,m in selections() for rep in range(C["replicates"])]
    obj(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,queue=queue))
    t=time.perf_counter();v=Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,p in enumerate(pool.map(work,queue,chunksize=1),1):
                v.update(p)
                if j%4==0:print(j,"actual life histories",time.perf_counter()-t,flush=True)
        steps=sum(b for a,b in v.items() if a.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==h for p,h in pins.items())
        result=dict(exit=0,counts=v,steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-t)
        obj(OUT/"native.json",result);print(json.dumps(result),flush=True)
    except BaseException as e:
        obj(OUT/"error.json",dict(exit=1,error=repr(e),partial=v));raise
if __name__=="__main__":main()
