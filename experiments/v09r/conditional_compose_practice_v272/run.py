"""Live relative-case composition and independent full-program validation."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import gzip
import json
import time

from compose_policy import (V271, Policy, WholePractice, capture_pairs, capture_pilot,
                            choose, code, fit, propose, schedule, select)
from applicability import Memory
from revision import learn_receipts

spec=spec_from_file_location("actual_v271_for_composition",V271/"run.py")
V=module_from_spec(spec);spec.loader.exec_module(V)
G,E,F,L,W=V.G,V.E,V.F,V.L,V.W
window,play,keep,diagnose=V.window,V.play,V.keep,V.diagnose
source,sources,sha,put=V.source,V.sources,V.sha,V.put

HERE=Path(__file__).resolve().parent
OUT=HERE/"run1"
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"];ADAPT=ARMS[:-1];NEW="compose"


def layout(t):
    return "old" if t<C["switch_to_new"] else "shift" if t<C["return_to_old"] else "return"


def life(index,style,k):
    seed=C["seed_start"]+10*index+k
    old=F.saved(source(index))
    if F.BANK is None:
        F.BANK=W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    base,_=L.load_parent(index)
    expr=old["methods"][style]["proposal"];macro,scope=tuple(old["macro"]),tuple(old["scope"])
    initial=E.Actor(base,scope,macro,expr)
    assert base.identity==old["source"] and initial.identity==old["actor_id"][style+"_kept"]
    root=Policy(initial.identity,macro)
    live={m:root for m in ARMS}
    mem={m:Memory() for m in ADAPT};history={m:[] for m in ADAPT};whole={m:WholePractice() for m in ADAPT}
    film=[]
    for t in range(C["cycles"]):
        where=layout(t);off=130000+1000*t
        before={m:a.state() for m,a in live.items()}
        cap,n,f=window(seed,where,off,C["deployment"],initial)
        tasks=n+f;deployed=play(tasks,initial,live)
        public=[(r["id"],r["point"]["atoms"]) for r,p in tasks if p is not None]
        worlds={r["id"]:p for r,p in tasks}
        practiced={};draft={};rival={}
        for role in ADAPT:
            a=live[role];book=whole[role];past=history[role];m=mem[role];fresh=[];di=[]
            ready=[(raw,r["results"][role]) for (raw,p),r in zip(tasks,deployed,strict=True)
                   if p is not None and not all(r["results"][role]["req"])]
            for _ in range(min(len(ready),C["deployment"]["diagnoses_per_arm"])):
                s=choose(ready,a,root.origin,past+fresh,m,t,public,book)
                j=next(j for j,(r,_) in enumerate(ready) if r["id"]==s["chosen"]["id"])
                r,out=ready.pop(j)
                event=diagnose(r,out,s["chosen"],worlds[r["id"]],initial,a,t)
                reply=m.receive(event,s["chosen"]["expect"])
                fresh.extend(learn_receipts(event,"current",root.origin,t))
                p,_=fit(m,past,fresh,t,book)
                actual=tuple(r["label"] for r in reply)
                assert code(p)==next(v for y,_,v in s["preanswer"] if y==actual)
                di.append(dict(selection=s,event=event,reply=reply,derived=code(p)))
            p,_=fit(m,past,fresh,t,book)
            q,_=fit(m,past,fresh,t,None)
            draft[role]=p;rival[role]=q if q is not None and code(p)!=code(q) else None
            practiced[role]=di
            past.extend(fresh)

        pilot=None;probe_pairs={r:[] for r in ADAPT}
        selected={r:"primary" for r in ADAPT};compound=None
        if any(draft.values()) or any(rival.values()):
            pc,_,f=window(seed,where,off+250,C["pilot"],initial)
            fs=[r for r,_ in f];raw={r["id"]:r for r in fs};by={r["id"]:(r,w) for r,w in f}
            batch={}
            for role in ADAPT:
                a=live[role]
                p=a.rewrite(draft[role]);q=a.rewrite(rival[role]) if rival[role] else None
                arms={"current":a,"primary":p,"rival":q}
                slots,opts=schedule(fs,a,p,q,C["pilot"]["comparisons_per_arm"],True)
                parts=[dict(r,runs=[G.play(by[r["task"]],initial,arms[k]) for k in r["roles"]]) for r in slots]
                s=select(parts);selected[role]=s
                probe_pairs[role]=capture_pilot(t,parts,raw)
                if role==NEW:
                    compound=propose(a,draft[role],rival[role],s,parts,raw,whole[role],t)
                batch[role]=dict(options=opts,played=parts)
            pilot=dict(capture=pc,batch=batch)

        defaults={r:(rival if selected[r]=="rival" else draft)[r] for r in ADAPT}
        nominated=dict(defaults)
        if compound is not None:
            nominated[NEW]=compound
        kept={r:False for r in ADAPT};written={r:[] for r in ADAPT};validation=None
        if any(nominated.values()):
            replacements={r:live[r].rewrite(p) for r,p in nominated.items() if p is not None}
            shadow=live[NEW].rewrite(defaults[NEW]) if compound is not None and defaults[NEW] is not None else None
            dc,n,f=window(seed,where,off+600,C["validation"],initial)
            programs={}
            for r,p in replacements.items():
                programs[r+"/before"]=live[r];programs[r+"/candidate"]=p
            if shadow is not None:programs[NEW+"/uncombined"]=shadow
            trial=play(n+f,initial,programs);raw={q["id"]:q for q,_ in n+f}
            for r,p in replacements.items():
                kept[r]=keep(trial,r)
                written[r]=capture_pairs(t,r,raw,trial,kept[r])
                if kept[r]:live[r]=p
            validation=dict(capture=dc,played=trial,candidates={r:p.state() for r,p in replacements.items()},
                            shadow=shadow.state() if shadow is not None else None)
        for r in ADAPT:
            whole[r].record(t,probe_pairs[r]+written[r])
        film.append(dict(cycle=t,layout=where,before=before,capture=cap,deployed=deployed,diagnostics=practiced,
                         primary=draft,rival=rival,pilot=pilot,chosen=selected,compound=compound,
                         validation=validation,kept=kept,pilot_pairs=probe_pairs,whole_pairs=written,
                         after={r:a.state() for r,a in live.items()}))
    held={}
    for where,off in (("old",140000),("shift",141000)):
        c,n,f=window(seed,where,off,C["held"],initial,True)
        held[where]=dict(capture=c,played=play(n+f,initial,live))
    return dict(seed=seed,source=old["seed"],style=style,replicate=k,macro=macro,scope=scope,original_rule=expr,
                initial=root.state(),life=film,held=held,final={r:a.state() for r,a in live.items()})


def counts(z):
    n=Counter(lives=1)
    def prefix(c):
        return sum(r["steps"] for k in ("ordinary","searches") for r in c[k])
    def panel(where,c,p):
        runs=[a for r in p for a in r["results"].values()]
        n.update({where+"_tasks":len(p),where+"_prefix_steps":prefix(c),where+"_runs":len(runs),
                  where+"_suffix_steps":sum(a["steps"] for a in runs)})
    for c in z["life"]:
        n["cycles"]+=1
        panel("deployment",c["capture"],c["deployed"])
        p=c["pilot"]
        n["pilot_prefix_steps"]+=prefix(p["capture"]) if p else 0
        for r,d in c["diagnostics"].items():
            trials=p["batch"][r]["played"] if p else []
            n.update({r+"_packets":len(d),r+"_tests":3*len(d),
                      r+"_diagnostic_steps":sum(a["run"]["steps"] for q in d for a in q["event"]["grid"][1:]),
                      r+"_pilot_pairs":len(trials),r+"_pilot_suffix_steps":sum(a["steps"] for q in trials for a in q["runs"]),
                      r+"_whole_pairs":len(c["whole_pairs"][r])})
        if q:=c["validation"]:
            panel("validation",q["capture"],q["played"])
            shadow=[r["results"][NEW+"/uncombined"] for r in q["played"] if NEW+"/uncombined" in r["results"]]
            n.update(shadow_runs=len(shadow),shadow_steps_included=sum(r["steps"] for r in shadow))
    for c in z["held"].values():panel("held",c["capture"],c["played"])
    return n


def work(args):
    z=life(*args)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)


def main():
    OUT.mkdir();(OUT/"data").mkdir()
    pins=json.loads((V271/"run1/start.json").read_bytes())["pins"]
    assert all(sha(p)==v for p,v in pins.items())
    pins.update({str(HERE/p):sha(HERE/p) for p in ("MODEL.md","contract.json","compose_policy.py","run.py","test_compose.py")})
    tasks=[(i,m,j) for i,m in sources() for j in range(C["replicates"])]
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,queue=tasks))
    n=Counter();st=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,k in enumerate(pool.map(work,tasks,chunksize=1),1):
                n.update(k)
                if j%4==0:print(j,"real lifetimes complete",round(time.perf_counter()-st,3),flush=True)
        steps=sum(v for k,v in n.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==v for p,v in pins.items())
        s=dict(exit=0,counts=n,steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-st)
        put(OUT/"native.json",s);print(json.dumps(s),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),completed_ordered=n))
        raise


if __name__=="__main__":
    main()
