"""Sensing revision in the original pursuit environment; no hidden truth to learner."""
import os
for n in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[n]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,sys,time
from observe import C,ARMS,V263,ScopeNet,setup,public_values,panel,run

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"contrast_design_v261"))
import chase261 as P
L=P.L;F=L.F;W=F.W
H=C["horizon"];DEST=HERE/"run1"

def prior(i):return V263/"chase_run1/data"/f"{26347300+i}.json.gz"

def fact(q):
    return {k:q[k] for k in ("id","atoms","delta","y")}

class Actor:
    def __init__(self,base,scope,word,p):
        self.base=base;self.scope=scope;self.word=word;self.net=ScopeNet(p)
        self.active=p is not None
        self.identity=base.identity if p is None else hashlib.sha256(json.dumps(
            [base.identity,scope,word,p["branch"],p["aliases"]],separators=(",",":")).encode()).hexdigest()

def whole(origin,actor,h,prior_pick=False):
    # Same native interpreter as F.run, with the opt-in public sensing hook before action.
    source,ob,history,last=origin;w=W.P.fork(source);recent=list(history);path=[];edits=[];slots=[];read=0
    current=();again=-1;start=list(map(int,ob.hero))
    for t in range(h):
        frame=W.public_view(ob,recent,last) if ob.legal[8] else None
        if not current and t>=again and frame is not None and actor.active and F.M.key(actor.base.rep,frame)==actor.scope:
            atoms,_=public_values(ob,frame,recent,last);read+=1
            if actor.net.at(atoms):
                current=actor.word;again=t+F.C["common"]["step_budget"]
                _,portrait=public_values(ob,frame,recent,last,True)
                edits.append(dict(t=t,scope=actor.scope,program=current,atoms=atoms,base_atoms=frame["atoms"],public=portrait))
        if current:
            token=current[0];current=current[1:];mode=token//8
            if mode:
                assert frame is not None
                page=frame["go"][1]%8+8
            else:page=frame["go"][0]%8 if frame is not None else W.P.choice(ob,recent,last)%8
            a=(page%8+token%8)%8+8*mode
            slots.append([t,token,page])
        else:
            a=frame["go"][F.M.act(actor.base.predictor.at(frame))] if frame is not None else W.P.choice(ob,recent,last)
        ob,ev=W.P.actual_step(w,a);path.append(ev);recent.append(ob.hero);last=a%8
        if w.done:break
    r=W.result(path,h);r["req"][1]=bool(r["req"][1] or prior_pick)
    return dict(**r,initial=start,actor=actor.identity,scope_reads=read,edits=edits,slots=slots)

def explore(seed,base,scope,macro,phase,params,held=False):
    lo,attempt,slots=params
    prefixes,origins=P.collect(seed,base,scope,macro,phase,lo,attempt,slots,hold=held)
    by={str(r["id"]):r for r in prefixes}
    opts={};records=[];roots={}
    def add(ticket,slot,r,frame):
        atoms,proof=public_values(r.o,frame,r.recent,r.last,True)
        opts[ticket]=(L.Pair(r,base,ticket,scope,macro),dict(id=ticket,atoms=atoms))
        roots[ticket]=slot
        return dict(atoms=atoms,public=proof)
    for slot,(p,e) in origins.items():
        hist=by[slot]["trace"]
        basebranch=p.a.fork();basebranch.trace=list(hist)
        details=add(f"{slot}/base",slot,basebranch,basebranch.frame())
        records.append(dict(id=f"{slot}/base",parent=slot,step=None,at=p.at,**details))
        for move in range(8):
            if not bool(p.a.o.legal[move]):continue
            r=p.a.fork();r.trace=list(hist)
            r.o,step=W.P.actual_step(r.w,move)
            r.recent.append(r.o.hero);r.last=move;r.trace.append(step)
            frame=r.frame() if r.active() else None
            ticket=f"{slot}/{move}";details={}
            if frame is not None and F.M.key(base.rep,frame)==scope:
                details=add(ticket,slot,r,frame)
            records.append(dict(id=ticket,parent=slot,step=step,at=r.w.t,**details))
    return dict(prefix=prefixes,exposures=records,root=roots),opts

def task(seed,base,scope,macro,train_slot,active,held=False):
    bank,opts=explore(seed,base,scope,macro,active,train_slot,held)
    return bank,opts,[q for _,q in opts.values()]

def case(i):
    z=F.saved(prior(i));s=C["seed_start"]+i
    result=dict(seed=s,archive=z["seed"],eligible=z["eligible"])
    if not z["eligible"]:return result
    if F.BANK is None:
        F.BANK=W.P.W.MapBank(W.P.MAPS);setup(W.P.W.DIR)
    base,entries=L.load_parent(i);scope=tuple(z["scope"]);macro=tuple(z["macro"])
    assert z["source"]==base.identity and next(tuple(e["program"]) for e in entries if tuple(e["ctx"])==scope)==macro
    capture,options,menu=task(s,base,scope,macro,C["train"],"train")
    keys=panel(menu,C["warm"],capture["root"])
    warm_raw=[P.probed(k,options) for k in keys]
    warm=[fact(q) for q in warm_raw]
    model={};methods={};receipt={};actors={"A":Actor(base,scope,macro,None)}
    # Wide active happens first to provide identical, genuinely delivered facts to the yoked controls.
    for m in ("wide_active","coarse_yoked","question_yoked","question_active"):
        receipt[m]=[]
        def do(k):
            q=P.probed(k,options);receipt[m].append(q)
            return fact(q)
        y=methods["wide_active"]["journal"] if m.endswith("_yoked") else None
        methods[m],model[m]=run(warm,menu_without(menu,keys),do,C["new_pairs"],m,y)
        actors[m]=Actor(base,scope,macro,methods[m]["proposal"])
    def ordinary(phase,r,held=False):
        st,n=C[r];col=[]
        for k in range(n):
            j=st+k*(2 if held else 1);o=F.fresh(s,phase,j)
            col.append(dict(ticket=j,map=int(o[0].map_id),results={m:whole(o,a,H) for m,a in actors.items()}))
        return col
    def focal(bank,opts,menu,n):
        ids=panel(menu,n,bank["root"]);out=[]
        for key in ids:
            p,e=opts[key];r=p.a
            orig=(r.w,r.o,r.recent,r.last)
            out.append(dict(ticket=key,at=p.at,prior_pick=p.already,map=int(r.w.map_id),
                results={m:whole(orig,a,H-p.at,p.already) for m,a in actors.items()}))
        return out,ids
    validation_capture,v,vmenu=task(s,base,scope,macro,C["dynamic_validation"],"train")
    vfocus,_=focal(validation_capture,v,vmenu,C["validation_focal"])
    validation=dict(ordinary=ordinary("train","validation_normal"),focal=vfocus)
    kept={}
    for m in ARMS:
        d=[int(b)-int(a) for w in validation.values() for q in w
           for a,b in zip(q["results"]["A"]["req"],q["results"][m]["req"])]
        kept[m]=methods[m]["proposal"] is not None and 1 in d and -1 not in d
        actors[m+"_kept"]=actors[m] if kept[m] else actors["A"]
    held_capture,u,umenu=task(s,base,scope,macro,C["dynamic_held"],"v264-held-focal",True)
    hf,ids=focal(held_capture,u,umenu,C["held_focal"])
    held=dict(ordinary=ordinary("v264-held-ordinary","held_normal",True),focal=hf)
    forecasts=[];views={m:b.view() for m,b in model.items()}
    for k in ids:
        q=u[k][1]
        p={m:b.forecast(q["atoms"],views[m]) for m,b in model.items()}
        actual=P.probed(k,u)
        forecasts.append(dict(prediction=p,actual=actual,selected={m:actors[m].net.at(q["atoms"]) for m in ARMS}))
    return dict(**result,source=base.identity,rep=base.rep,scope=scope,macro=macro,train=capture,menu=menu,
        warm_raw=warm_raw,warm=warm,methods=methods,practice_raw=receipt,
        validation_capture=validation_capture,validation=validation,held_capture=held_capture,held=held,
        kept=kept,marginal=forecasts,ids={m:a.identity for m,a in actors.items()})

def menu_without(menu,keys):
    chosen=set(keys)
    return [q for q in menu if q["id"] not in chosen]

def stats(z):
    c=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return c
    for stage in ("train","validation_capture","held_capture"):
        p=z[stage]
        c.update({stage+"_prefix_steps":sum(len(x["trace"]) for x in p["prefix"]),
                  stage+"_prelude_steps":sum(x["step"] is not None for x in p["exposures"]),
                  stage+"_inventory":len(p["root"])})
    c.update(warm_pairs=len(z["warm_raw"]),warm_steps=sum(q["physical"] for q in z["warm_raw"]),
             held_pairs=len(z["marginal"]),held_pairs_steps=sum(q["actual"]["physical"] for q in z["marginal"]))
    for m,q in z["practice_raw"].items():c.update({m+"_pairs":len(q),m+"_steps":sum(r["physical"] for r in q)})
    for k in ("validation","held"):
        for mode,rows in z[k].items():
            all_=[d for t in rows for d in t["results"].values()]
            c.update({k+"_"+mode+"_runs":len(all_),k+"_"+mode+"_steps":sum(x["steps"] for x in all_)})
    return c

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,z):
    with p.open("x",encoding="utf8") as f:json.dump(z,f,indent=2,allow_nan=False)
def work(i):
    z=case(i)
    with gzip.open(DEST/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    return stats(z)
def main():
    DEST.mkdir();(DEST/"data").mkdir()
    pins=json.loads((V263/"chase_run1/start.json").read_bytes())["inputs"]
    assert all(sha(p)==h for p,h in pins.items())
    paths=[HERE/n for n in ("MODEL.md","contract.json","chase.py","observe.py","test_questions.py")]
    frozen={**pins,**{str(p):sha(p) for p in paths+[prior(i) for i in range(C["n"])]}}
    put(DEST/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=frozen))
    summary=Counter();tic=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,r in enumerate(pool.map(work,range(C["n"]),chunksize=1),1):
                summary.update(r)
                if j%8==0:print(j,"real clusters",time.perf_counter()-tic,flush=True)
        steps=sum(v for k,v in summary.items() if k.endswith("_steps"))
        assert steps<=C["max_environment_steps"] and all(sha(p)==h for p,h in frozen.items())
        done=dict(exit=0,counts=summary,steps=steps,optimizer_steps=0,inputs=len(frozen),seconds=time.perf_counter()-tic)
        put(DEST/"native.json",done);print(json.dumps(done),flush=True)
    except BaseException as e:
        put(DEST/"error.json",dict(exit=1,error=repr(e),partial=summary));raise
if __name__=="__main__":main()
