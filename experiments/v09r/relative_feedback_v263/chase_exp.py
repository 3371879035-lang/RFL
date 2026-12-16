"""Real one-step counterfactual backgrounds for ongoing pursuit practice."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip,hashlib,json,sys,time
from relations import C,ARMS,CHASE_TERMS,Policy,run,public_tests,V262
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"contrast_design_v261"))
import chase261 as P
L=P.L;F=L.F
K=C["chase"];H=128
OUT=HERE/"chase_run1"

def prior(i):
    return V262/"chase_run1/data"/f"{26247300+i}.json.gz"

def fact(q,name=None):
    return dict(id=q["id"] if name is None else name,atoms=q["atoms"],delta=q["delta"],y=q["y"])

def delta(a,b):
    return [int(y)-int(x) for x,y in zip(a["req"],b["req"])]

def backgrounds(base,scope,word,prefix,parents):
    starts={str(q["id"]):q for q in prefix if q["obs"] is not None}
    options={};rels={};attempt=[]
    for slot,(p,ancestor) in parents.items():
        history=starts[slot]["trace"]
        for move in range(8):
            if not bool(p.a.o.legal[move]):continue
            r=p.a.fork();r.trace=list(history)
            r.o,e=F.W.P.actual_step(r.w,move)
            r.recent.append(r.o.hero);r.last=move;r.trace.append(e)
            o=r.frame() if r.active() else None
            match=bool(o is not None and F.M.key(base.rep,o)==scope)
            ticket=f"{slot}/{move}"
            attempt.append(dict(ticket=ticket,parent=slot,at=r.w.t,step=e,obs=o,eligible=match))
            if match:
                options[ticket]=(L.Pair(r,base,ticket,scope,word),
                                 dict(id=ticket,atoms=[int(v) for v in o["atoms"]]))
                rels[ticket]=slot
    return attempt,options,rels

def case(i):
    z=F.saved(prior(i));seed=K["seed_start"]+i
    root=dict(seed=seed,archive=z["seed"],eligible=z["eligible"])
    if not z["eligible"]:return root
    if F.BANK is None:F.BANK=F.W.P.W.MapBank(F.W.P.MAPS)
    base,entries=L.load_parent(i)
    scope=tuple(z["scope"]);word=tuple(z["macro"])
    assert z["source"]==base.identity and next(tuple(t["program"]) for t in entries if tuple(t["ctx"])==scope)==word
    past=z["past"]+[fact(t["fact"],"v262/"+t["ticket"]) for t in z["methods"]["literal_active"]["journal"]]
    features=public_tests(past,CHASE_TERMS,K["atom_tests"])
    def collect(phase,setting,held=False):
        a,b,c=K[setting];return P.collect(seed,base,scope,word,phase,a,b,c,hold=held)
    prefix,starts=collect("train","bank")
    fork_log,options,rel=backgrounds(base,scope,word,prefix,starts)
    menu=[r for _,r in options.values()]
    actual={};methods={};models={};actors={"A":Policy(None,base,scope,word)}
    for m in ARMS:
        actual[m]=[]
        def intervene(id):
            q=P.probed(id,options);actual[m].append(q)
            return fact(q)
        y=methods["growth"]["journal"] if m=="relations_yoked" else None
        methods[m],brain,models[m]=run(past,menu,CHASE_TERMS,features,rel,intervene,K["query"],m,y)
        actors[m]=Policy(methods[m]["proposal"],base,scope,word)
    def normal(phase,which,odd=False):
        start,n=K[which];out=[]
        for j in range(n):
            ticket=start+j*(2 if odd else 1);r=F.fresh(seed,phase,ticket)
            out.append(dict(ticket=ticket,map=int(r[0].map_id),results={m:F.run(r,b,H)[0] for m,b in actors.items()}))
        return out
    def focal(catalogue):
        out=[]
        for id,(p,e) in catalogue.items():
            a=p.a;r=(a.w,a.o,a.recent,a.last)
            f={m:F.run(r,b,H-p.at)[0] for m,b in actors.items()}
            for t in f.values():t["req"][1]=bool(p.already or t["req"][1])
            out.append(dict(ticket=id,map=int(r[0].map_id),at=p.at,earlier=p.already,results=f))
        return out
    vpre,vbank=collect("train","validation_focal")
    validate=dict(normal=normal("train","validation_normal"),focal=focal(vbank))
    kept={}
    for m in ARMS:
        d=[q for r in validate.values() for z in r for q in delta(z["results"]["A"],z["results"][m])]
        kept[m]=methods[m]["proposal"] is not None and 1 in d and -1 not in d
        actors[m+"_kept"]=actors[m] if kept[m] else actors["A"]
    epre,ebank=collect("v263-held-focal","held_focal",True)
    held=dict(normal=normal("v263-held-normal","held_normal",True),focal=focal(ebank))
    single=[]
    for id,(_,e) in ebank.items():
        p={m:actors[m].at(e["atoms"]) for m in ARMS}
        single.append(dict(applies=p,receipt=P.probed(id,ebank)))
    return dict(**root,source=base.identity,rep=base.rep,scope=scope,macro=word,past=past,features=features,
                train_prefix=prefix,preludes=fork_log,parents=rel,menu=menu,actual=actual,methods=methods,
                validate_prefix=vpre,validation=validate,held_prefix=epre,kept=kept,held=held,single=single,
                actors={m:a.signature for m,a in actors.items()})

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)
def count(z):
    n=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return n
    n.update(past=len(z["past"]),choices=len(z["menu"]),prelude_steps=len(z["preludes"]),
             held_pairs=len(z["single"]),held_pairs_steps=sum(o["receipt"]["physical"] for o in z["single"]))
    for k in ("train_prefix","validate_prefix","held_prefix"):
        n[k]=len(z[k]);n[k+"_steps"]=sum(len(w["trace"]) for w in z[k])
    for m,p in z["actual"].items():
        n[m+"_pairs"]=len(p);n[m+"_steps"]=sum(q["physical"] for q in p)
    for a in ("validation","held"):
        for b,group in z[a].items():
            ran=[r for g in group for r in g["results"].values()]
            n[a+"_"+b+"_runs"]=len(ran);n[a+"_"+b+"_steps"]=sum(r["steps"] for r in ran)
    return n

def work(i):
    z=case(i)
    with gzip.open(OUT/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    return count(z)

def main():
    from datetime import datetime,timezone
    OUT.mkdir();(OUT/"data").mkdir()
    files=[HERE/n for n in ("MODEL.md","contract.json","relations.py","chase_exp.py","test_relations.py")]
    frozen=json.loads((V262/"chase_run1/start.json").read_bytes())["input_sha"]
    assert all(sha(p)==h for p,h in frozen.items())
    pins={**frozen,**{str(p):sha(p) for p in files+[prior(i) for i in range(K["n"])]}}
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins));start=time.perf_counter()
    totals=Counter()
    try:
        with ProcessPoolExecutor(max_workers=K["workers"]) as pool:
            for i,item in enumerate(pool.map(work,range(K["n"]),chunksize=1),1):
                totals.update(item)
                if i%8==0:print(i,"pursuit clusters",time.perf_counter()-start,flush=True)
        steps=sum(v for k,v in totals.items() if k.endswith("_steps"))
        assert steps<=K["max_steps"] and all(sha(p)==h for p,h in pins.items())
        done=dict(exit=0,counts=totals,environment_steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-start)
        put(OUT/"native.json",done);print(json.dumps(done),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),partial=totals));raise
if __name__=="__main__":main()
