"""Actual disagreement trials, then independent full-policy adoption."""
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

from competition import V270, WholePractice, capture_pairs, capture_pilot, choose, code, fit, schedule, select
from applicability import Memory
from revision import Policy, learn_receipts

spec=spec_from_file_location("prior_actual_v270_runner",V270/"run.py")
V=module_from_spec(spec);spec.loader.exec_module(V)
E,F,L,W,G=V.E,V.F,V.L,V.W,V.V.G
window,play,keep,diagnose=V.window,V.play,V.keep,V.diagnose
source,sources,sha,put=V.source,V.sources,V.sha,V.put

HERE=Path(__file__).resolve().parent
OUT=HERE/"run1"
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"];ADAPT=ARMS[:-1]


def layout(t):
    return "old" if t<C["switch_to_new"] else "shift" if t<C["return_to_old"] else "return"


def case(i,m,k):
    seed=C["seed_start"]+10*i+k
    old=F.saved(source(i))
    if F.BANK is None:
        F.BANK=W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    base,_=L.load_parent(i)
    rule=old["methods"][m]["proposal"];scope,macro=tuple(old["scope"]),tuple(old["macro"])
    initial=E.Actor(base,scope,macro,rule)
    assert old["source"]==base.identity and initial.identity==old["actor_id"][m+"_kept"]
    origin=Policy(initial.identity,macro)
    alive={r:origin for r in ARMS};film=[]
    memory={r:Memory() for r in ADAPT};past={r:[] for r in ADAPT}
    book={r:WholePractice() for r in ADAPT}
    for t in range(C["cycles"]):
        lay=layout(t);off=110000+1000*t
        olds={r:a.state() for r,a in alive.items()}
        cap,n,f=window(seed,lay,off,C["deployment"],initial)
        tasks=n+f;played=play(tasks,initial,alive)
        worlds={r["id"]:p for r,p in tasks}
        views=[(r["id"],r["point"]["atoms"]) for r,p in tasks if p is not None]
        repair={};drafts={};alternatives={};retrieval={}
        for r in ADAPT:
            a=alive[r];read=book[r];mem=memory[r];hist=past[r];fresh=[];diag=[]
            ready=[(row,b["results"][r]) for (row,p),b in zip(tasks,played,strict=True)
                   if p is not None and not all(b["results"][r]["req"])]
            for j in range(min(len(ready),C["deployment"]["diagnoses_per_arm"])):
                s=choose(ready,a,origin.origin,hist+fresh,mem,t,views,read)
                target=s["chosen"]["id"]
                pos=next(j for j,(row,_) in enumerate(ready) if row["id"]==target)
                raw,ans=ready.pop(pos)
                e=diagnose(raw,ans,s["chosen"],worlds[target],initial,a,t)
                feedback=mem.receive(e,s["chosen"]["expect"])
                fresh.extend(learn_receipts(e,"current",origin.origin,t))
                now,_=fit(mem,hist,fresh,t,read)
                lab=tuple(x["label"] for x in feedback)
                assert code(now)==next(p for y,_,p in s["preanswer"] if y==lab)
                diag.append(dict(select=s,event=e,feedback=feedback,after_draft=code(now)))
            primary,extra=fit(mem,hist,fresh,t,read)
            rival=None
            if r!="single":
                q,_=fit(mem,hist,fresh,t,None)
                if q is not None and code(q)!=code(primary):rival=q
            drafts[r]=primary;alternatives[r]=rival
            retrieval[r]=extra;repair[r]=diag
            hist.extend(fresh)

        test=None;first={r:[] for r in ADAPT}
        nomination={r:"primary" for r in ADAPT}
        if any(drafts.values()) or any(alternatives.values()):
            pc,_,f=window(seed,lay,off+250,C["pilot"],initial)
            select_from={q["id"]:(q,p) for q,p in f}
            candidates=[q for q,_ in f]
            jobs={}
            for r in ADAPT:
                a=alive[r]
                first_policy=a.rewrite(drafts[r]) if drafts[r] else a
                second_policy=a.rewrite(alternatives[r]) if alternatives[r] else None
                reading={"current":a,"primary":first_policy,"rival":second_policy}
                ss,options=schedule(candidates,a,first_policy,second_policy,C["pilot"]["comparisons_per_arm"],r=="disagree")
                works=[dict(sel,runs=[G.play(select_from[sel["task"]],initial,reading[j]) for j in sel["roles"]])
                       for sel in ss]
                nomination[r]=select(works)
                jobs[r]=dict(options=options,selected=works)
                first[r]=capture_pilot(t,works,{q["id"]:q for q in candidates})
            test=dict(capture=pc,jobs=jobs)

        proposed={r:alternatives[r] if nomination[r]=="rival" else drafts[r] for r in ADAPT}
        written={r:[] for r in ADAPT};kept={r:False for r in ADAPT}
        adopted=None
        if any(proposed.values()):
            new={r:alive[r].rewrite(q) for r,q in proposed.items() if q is not None}
            shadow={r:alive[r].rewrite(drafts[r]) for r in new if nomination[r]=="rival" and drafts[r] is not None}
            dc,n,f=window(seed,lay,off+600,C["validation"],initial)
            work={}
            for r,p in new.items():
                work[r+"/before"]=alive[r]
                work[r+"/candidate"]=p
                if r in shadow:work[r+"/original_nomination"]=shadow[r]
            trial=play(n+f,initial,work);raw={q["id"]:q for q,_ in n+f}
            for r,p in new.items():
                kept[r]=keep(trial,r)
                written[r]=capture_pairs(t,r,raw,trial,kept[r])
                if kept[r]:alive[r]=p
            adopted=dict(capture=dc,played=trial,challengers={r:p.state() for r,p in new.items()},
                         shadows={r:p.state() for r,p in shadow.items()})
        for r in ADAPT:
            book[r].record(t,first[r]+written[r])
        film.append(dict(cycle=t,layout=lay,before=olds,capture=cap,played=played,diagnosis=repair,
                         primary=drafts,rival=alternatives,retrieval=retrieval,pilot=test,nomination=nomination,
                         validation=adopted,kept=kept,pilot_pairs=first,whole_pairs=written,
                         after={r:a.state() for r,a in alive.items()}))
    held={}
    for lay,off in (("old",120000),("shift",121000)):
        cap,n,f=window(seed,lay,off,C["held"],initial,True)
        held[lay]=dict(capture=cap,played=play(n+f,initial,alive))
    return dict(seed=seed,source=old["seed"],style=m,replicate=k,macro=macro,scope=scope,original_rule=rule,
                initial=origin.state(),life=film,held=held,final={r:q.state() for r,q in alive.items()})


def counts(z):
    n=Counter(lives=1)
    def prefix(cap):
        return sum(q["steps"] for key in ("ordinary","searches") for q in cap[key])
    def panel(phase,cap,played):
        n.update({phase+"_tasks":len(played),phase+"_prefix_steps":prefix(cap),
                  phase+"_runs":sum(len(q["results"]) for q in played),
                  phase+"_suffix_steps":sum(v["steps"] for q in played for v in q["results"].values())})
    for c in z["life"]:
        n["cycles"]+=1
        panel("deployment",c["capture"],c["played"])
        if v:=c["pilot"]:
            n["pilot_prefix_steps"]+=prefix(v["capture"])
        else:
            n["pilot_prefix_steps"]+=0
        for r,d in c["diagnosis"].items():
            n.update({r+"_packets":len(d),r+"_tests":3*len(d),
                      r+"_diagnostic_steps":sum(y["run"]["steps"] for x in d for y in x["event"]["grid"][1:]),
                      r+"_pilot_pairs":len(c["pilot_pairs"][r]),r+"_whole_pairs":len(c["whole_pairs"][r])})
            tested=v["jobs"][r]["selected"] if v else []
            n[r+"_pilot_suffix_steps"]+=sum(a["steps"] for q in tested for a in q["runs"])
        if x:=c["validation"]:
            panel("validation",x["capture"],x["played"])
            shadow=[v for q in x["played"] for m,v in q["results"].items() if m.endswith("/original_nomination")]
            n.update(shadow_runs=len(shadow),shadow_steps_included=sum(v["steps"] for v in shadow))
    for x in z["held"].values():
        panel("held",x["capture"],x["played"])
    return n


def work(q):
    z=case(*q)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)


def main():
    OUT.mkdir();(OUT/"data").mkdir()
    pins=json.loads((V270/"run1/start.json").read_bytes())["pins"]
    assert all(sha(p)==v for p,v in pins.items())
    pins.update({str(HERE/n):sha(HERE/n) for n in ("MODEL.md","contract.json","competition.py","run.py","test_competition.py")})
    queue=[(i,m,k) for i,m in sources() for k in range(C["replicates"])]
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),queue=queue,pins=pins))
    t=time.perf_counter();n=Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,a in enumerate(pool.map(work,queue,chunksize=1),1):
                n.update(a)
                if j%4==0:print(j,"native lives complete",round(time.perf_counter()-t,3),flush=True)
        steps=sum(x for k,x in n.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==v for p,v in pins.items())
        q=dict(exit=0,counts=n,steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-t)
        put(OUT/"native.json",q);print(json.dumps(q),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),completed_ordered=n))
        raise


if __name__=="__main__":main()
