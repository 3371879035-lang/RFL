"""Prospective test of opening local hypotheses on a real contradiction."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import gzip,json,time

from local_head import LocalLearner,Learner,V273,origins,receive
from revision import plan,dlt

spec=spec_from_file_location("v273_runtime_for_local_scope",V273/"run.py")
V=module_from_spec(spec);spec.loader.exec_module(V)
G,E,F,L,W=V.G,V.E,V.F,V.L,V.W
window,play,sha,put=V.window,V.play,V.sha,V.put
HERE=Path(__file__).resolve().parent;OUT=HERE/"run1"
C=json.loads((HERE/"contract.json").read_bytes());A=C["arms"];M=A[1]


def active_case(i,old,k):
    seed=C["seed_start"]+10*i+k
    if F.BANK is None:
        F.BANK=W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    base,_=L.load_parent(old["source"]-26561800)
    native=E.Actor(base,tuple(old["scope"]),tuple(old["macro"]),old["original_rule"])
    assert native.identity==old["before"]["root"]
    model={m:(LocalLearner if m==M else Learner)(old) for m in A}
    live={m:s.base for m,s in model.items()}
    reference=model[M]
    timeline=[]
    view=old["layout"];elsewhere="old" if view=="shift" else "shift"
    phases=(view,elsewhere,elsewhere,view)
    for t,where in enumerate(phases):
        off=150000+3000*t
        originally={m:p.state() for m,p in live.items()}
        dc,n,f=window(seed,where,off,C["deployment"],native)
        deployed=play(n+f,native,live)
        pc,_,f=window(seed,where,off+500,C["practice"],native)
        real={r["id"]:(r,w) for r,w in f if reference.relevant(r)}
        candidates=[r for r,w in real.values()]
        trial={};work={};draft={}
        for m in A:
            agent=model[m];ready=candidates[:];log=[]
            for j in range(min(len(ready),C["practice"]["max_pairs"])):
                a,b=agent.ask(ready,True)
                r=ready[a];world=real[r["id"]]
                log.append(dict(available=[q["id"] for q in ready],predictions=b,task=r["id"],
                                first=ready[0]["id"],before=agent.table()))
                ready.pop(a)
                result=[G.play(world,native,p) for p in (agent.D,agent.O)]
                fact,change=receive(agent,f'probe/{t}/{r["id"]}',t,r,[o["req"] for o in result])
                log[-1].update(played=result,fact=fact,new_hypotheses=change,after=agent.table())
            h,kind=agent.draft(t)
            work[m]=agent.policy(h);draft[m]=dict(cut=h,kind=kind,policy=work[m].state())
            trial[m]=log

        vc,n,f=window(seed,where,off+1200,C["validation"],native)
        cases=n+[q for q in f if reference.relevant(q[0])][:C["validation"]["max_relevant"]]
        index={r["id"]:r for r,_ in cases}
        programs={"fixed_original":reference.original,"uncombined_D":reference.D}
        for m in A:
            programs[m+"/current"]=live[m]
            if work[m].id!=live[m].id:programs[m+"/nomination"]=work[m]
        result=play(cases,native,programs);kept={m:False for m in A}
        later={m:[] for m in A};same={}
        for m in A:
            same[m]=work[m].id==live[m].id
            if same[m]:
                continue
            start,end=m+"/current",m+"/nomination"
            delta=[]
            for rr in result:
                b,e=rr["results"][start],rr["results"][end]
                x=index[rr["task"]];dd=dlt(b["req"],e["req"]);delta+=dd
                if reference.relevant(x):
                    q=plan(b["chosen"]),plan(e["chosen"])
                    if q in (reference.pair,reference.pair[::-1]):
                        p=[b["req"],e["req"]] if q==reference.pair else [e["req"],b["req"]]
                        row,changed=receive(model[m],f'whole/{t}/{rr["task"]}',t,x,p)
                        later[m].append(dict(fact=row,new_hypotheses=changed))
            kept[m]=1 in delta and -1 not in delta
            if kept[m]:
                live[m]=work[m]
        timeline.append(dict(cycle=t,layout=where,before=originally,
                             deployment=dict(capture=dc,played=deployed),
                             practice=dict(capture=pc,eligible=[r["id"] for r in candidates],played=trial),
                             draft=draft,validation=dict(capture=vc,played=result,same=same,feedback=later),
                             kept=kept,after={m:p.state() for m,p in live.items()}))

    held={}
    for where,off in (("old",170000),("shift",171000)):
        sc,n,f=window(seed,where,off,C["held"],native,True)
        use=n+[q for q in f if reference.relevant(q[0])][:C["held"]["max_relevant"]]
        held[where]=dict(capture=sc,played=play(use,native,
            {**live,"fixed_original":reference.original,"uncombined_D":reference.D}))
    return dict(seed=seed,replicate=k,source_index=i,origin=old,
                life=timeline,held=held,final={m:p.state() for m,p in live.items()})


def counts(z):
    n=Counter(lives=1)
    def prefixes(p):
        return sum(r["steps"] for k in ("ordinary","searches") for r in p[k])
    def panel(k,d):
        b=[r for q in d["played"] for r in q["results"].values()]
        n.update({k+"_prefix_steps":prefixes(d["capture"]),k+"_tasks":len(d["played"]),
                  k+"_runs":len(b),k+"_suffix_steps":sum(x["steps"] for x in b)})
    for c in z["life"]:
        n["cycles"]+=1
        panel("deployment",c["deployment"]);p=c["practice"];panel("validation",c["validation"])
        n["practice_prefix_steps"]+=prefixes(p["capture"])
        for m,a in p["played"].items():
            n.update({m+"_practice_pairs":len(a),m+"_practice_steps":sum(x["steps"] for q in a for x in q["played"]),
                      m+"_whole_feedback_pairs":len(c["validation"]["feedback"][m])})
        n["read_only_validation_steps_included"]+=sum(x["steps"] for a in c["validation"]["played"]
            for m,x in a["results"].items() if m in ("fixed_original","uncombined_D"))
    for c in z["held"].values():panel("held",c)
    return n


def execute(arg):
    z=active_case(*arg)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)


def main():
    OUT.mkdir();(OUT/"data").mkdir()
    pins=json.loads((V273/"run1/start.json").read_bytes())["pins"]
    assert all(sha(p)==v for p,v in pins.items())
    pins.update({str(HERE/p):sha(HERE/p) for p in ("MODEL.md","contract.json","local_head.py","run.py","test_local_head.py")})
    cohort=list(origins())
    assert len(cohort)==7
    tasks=[(i,p,j) for i,p in enumerate(cohort) for j in range(C["replicates"])]
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,
         cohort=[(p["seed"],p["cycle"]) for p in cohort],queue=[(i,k) for i,p,k in tasks]))
    st=time.perf_counter();n=Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,v in enumerate(pool.map(execute,tasks,chunksize=1),1):
                n.update(v)
                if j%3==0:print(j,"actual local revision lives complete",round(time.perf_counter()-st,3),flush=True)
        steps=sum(v for k,v in n.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==v for p,v in pins.items())
        result=dict(exit=0,steps=steps,counts=n,seconds=time.perf_counter()-st,inputs=len(pins),optimizer_steps=0)
        put(OUT/"native.json",result);print(json.dumps(result),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),completed_ordered=n));raise


if __name__=="__main__":
    main()
