"""Run the whole-practice writer through the unchanged pursuit interpreter."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import gzip
import json
import time

from trial_memory import V269, WholePractice, capture_pairs, choose, fit, code
from applicability import Memory
from revision import Policy, learn_receipts

spec=spec_from_file_location("paired_pursuit_runtime_v269",V269/"experiment.py")
V=module_from_spec(spec)
spec.loader.exec_module(V)
E,F,L,W=V.E,V.F,V.L,V.W
window,play,keep,diagnose=V.window,V.play,V.keep,V.diagnose
sha,put,source,sources=V.sha,V.put,V.source,V.sources

HERE=Path(__file__).resolve().parent
OUT=HERE/"run1"
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=tuple(C["arms"])
ADAPTIVE=ARMS[:-1]


def layout(t):
    return "old" if t<C["switch_to_new"] else "shift" if t<C["return_to_old"] else "return"


def case(i,m,rep):
    old=F.saved(source(i))
    seed=C["seed_start"]+10*i+rep
    if F.BANK is None:
        F.BANK=W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    base,_=L.load_parent(i)
    proposal=old["methods"][m]["proposal"]
    macro,scope=tuple(old["macro"]),tuple(old["scope"])
    initial=E.Actor(base,scope,macro,proposal)
    assert old["source"]==base.identity and initial.identity==old["actor_id"][m+"_kept"]
    origin=Policy(initial.identity,macro)
    policies={r:origin for r in ARMS}
    memory={r:Memory() for r in ADAPTIVE}
    whole={r:WholePractice() for r in ADAPTIVE}
    past={r:[] for r in ADAPTIVE}
    life=[]
    for t in range(C["cycles"]):
        ph=layout(t)
        off=90000+1000*t
        pre={r:p.state() for r,p in policies.items()}
        cap,n,f=window(seed,ph,off,C["deployment"],initial)
        tasks=n+f
        played=play(tasks,initial,policies)
        by_task={r["id"]:world for r,world in tasks}
        seen=[(r["id"],r["point"]["atoms"]) for r,world in tasks if world is not None]
        practice={};proposals={};retrieval={};without=None
        for r in ADAPTIVE:
            actor=policies[r]
            can_read=whole[r] if r=="practice_learning" else None
            ready=[(raw,ans["results"][r]) for (raw,world),ans in zip(tasks,played,strict=True)
                   if world is not None and not all(ans["results"][r]["req"])]
            new=[];log=[]
            for _ in range(min(len(ready),C["deployment"]["diagnoses_per_arm"])):
                s=choose(ready,actor,origin.origin,past[r]+new,memory[r],t,seen,can_read)
                target=s["chosen"]["id"]
                j=next(j for j,(raw,_) in enumerate(ready) if raw["id"]==target)
                raw,ans=ready.pop(j)
                event=diagnose(raw,ans,s["chosen"],by_task[target],initial,actor,t)
                feedback=memory[r].receive(event,s["chosen"]["expect"])
                new.extend(learn_receipts(event,"current",origin.origin,t))
                draft,_=fit(memory[r],past[r],new,t,can_read)
                labels=tuple(x["label"] for x in feedback)
                replay=next(p for ans,_,p in s["preanswer"] if ans==labels)
                assert replay==code(draft),(seed,t,r,target,replay,code(draft))
                log.append(dict(select=s,event=event,feedback=feedback,after_draft=code(draft)))
            proposals[r],evidence=fit(memory[r],past[r],new,t,can_read)
            retrieval[r]=evidence
            if can_read is not None:
                without,_=fit(memory[r],past[r],new,t,None)
            past[r].extend(new)
            practice[r]=log
        p="practice_learning"
        different=code(proposals[p])!=code(without)
        drafts={r:policies[r].rewrite(q) for r,q in proposals.items() if q is not None}
        ref=policies[p].rewrite(without) if different and without is not None else None
        kept={r:False for r in ADAPTIVE}
        validation=None
        pairs={r:[] for r in ADAPTIVE}
        if drafts or different:
            c,n,f=window(seed,ph,off+300,C["adoption"],initial)
            work={}
            for r,q in drafts.items():
                work[r+"/before"]=policies[r]
                work[r+"/candidate"]=q
            if different:
                work[p+"/before"]=policies[p]
            if ref is not None:
                work[p+"/shadow"]=ref
            trial=play(n+f,initial,work)
            validation=dict(capture=c,played=trial,drafts={r:q.state() for r,q in drafts.items()},
                            shadow=ref.state() if ref else None)
            raw={j["id"]:j for j,_ in n+f}
            for r in drafts:
                kept[r]=keep(trial,r)
                pairs[r]=capture_pairs(t,r,raw,trial,kept[r])
            # The fitting and the actual whole-policy decision are now over. Only
            # these actually played current/candidate pairs become available later.
            for r in ADAPTIVE:
                whole[r].record(t,pairs[r])
                if kept[r]:
                    policies[r]=drafts[r]
        life.append(dict(cycle=t,layout=ph,before=pre,capture=cap,played=played,practice=practice,
                         proposed=proposals,retrieved_whole=retrieval,without_whole=without,different=different,
                         validation=validation,kept=kept,recorded_whole=pairs,
                         after={r:q.state() for r,q in policies.items()}))
    held={}
    for p,off in (("old",100000),("shift",101000)):
        cap,n,f=window(seed,p,off,C["held"],initial,True)
        held[p]=dict(capture=cap,played=play(n+f,initial,policies))
    return dict(seed=seed,source=old["seed"],style=m,replicate=rep,original_rule=proposal,
                macro=macro,scope=scope,initial=origin.state(),life=life,held=held,
                final={r:q.state() for r,q in policies.items()})


def counts(z):
    n=Counter(lives=1)
    def panel(name,cap,played):
        n.update({name+"_tasks":len(played),name+"_runs":sum(len(q["results"]) for q in played),
                  name+"_prefix_steps":sum(q["steps"] for k in ("ordinary","searches") for q in cap[k]),
                  name+"_suffix_steps":sum(e["steps"] for q in played for e in q["results"].values())})
    for c in z["life"]:
        n["cycles"]+=1
        panel("deployment",c["capture"],c["played"])
        for r,dat in c["practice"].items():
            n.update({r+"_packets":len(dat),r+"_tests":len(dat)*3,
                r+"_test_steps":sum(v["run"]["steps"] for q in dat for v in q["event"]["grid"][1:]),
                r+"_whole_pairs":len(c["recorded_whole"][r])})
        if v:=c["validation"]:
            panel("adoption",v["capture"],v["played"])
            shadow=[x["results"]["practice_learning/shadow"] for x in v["played"]
                    if "practice_learning/shadow" in x["results"]]
            n.update(shadow_runs=len(shadow),shadow_steps_included=sum(x["steps"] for x in shadow))
    for m in z["held"].values():
        panel("held",m["capture"],m["played"])
    return n


def work(q):
    z=case(*q)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    inputs=json.loads((V269/"run1/start.json").read_bytes())["pins"]
    assert all(sha(p)==v for p,v in inputs.items())
    inputs.update({str(HERE/x):sha(HERE/x) for x in
                   ("MODEL.md","contract.json","trial_memory.py","run.py","test_trial_memory.py")})
    queue=[(i,m,r) for i,m in sources() for r in range(C["replicates"])]
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),queue=queue,pins=inputs))
    totals=Counter();st=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,x in enumerate(pool.map(work,queue,chunksize=1),1):
                totals.update(x)
                if j%4==0:
                    print(j,"actual lives completed",round(time.perf_counter()-st,3),flush=True)
        steps=sum(x for k,x in totals.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==v for p,v in inputs.items())
        report=dict(exit=0,counts=totals,steps=steps,optimizer_steps=0,
                    inputs=len(inputs),seconds=time.perf_counter()-st)
        put(OUT/"native.json",report)
        print(json.dumps(report),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),completed_ordered=totals))
        raise


if __name__=="__main__":
    main()
