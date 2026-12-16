"""Read evidentiary trajectories, reproduce attribution/retention, and compare real policies."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from run_313 import (C,HERE,OUT,REPO,Drive,Runtime,MODES,load_programs,recover,jobs,
                     check_answer,read,rr,write,digest,normalize,select)
from audit_296 import physical,relation
from rfl_revisable_policy_v313 import ask,bound_from_success,learn,questions


def verify_trace(row,world,programs,plan,q=None):
    physical(row,world)
    trace=rr(row).trace
    d=Drive((Runtime(p) for p in programs),plan,q)
    for t,v in enumerate(trace):
        assert d.act(t,v.at.x,v.at.base,trace[:t])==v.at.action
    assert d.fork==row["fork"] and normalize(d.log)==row["route"]


def novel(row):
    return all(any(t["at"]["action"]!=a["intents"][j] for t,a in zip(row["trace"],row["route"],strict=True))
               for j in range(len(row["route"][0]["intents"])))


def switches(row):
    return [(t,*c) for t,r in enumerate(row["route"]) for c in r["switches"]]


def witness(row):
    return dict(case=row["case"],result=row["result"],fork=row["fork"],actions=[t["at"]["action"] for t in row["trace"]],
                switches=switches(row),novel=novel(row))


def worker(job):
    i,s,*source=job
    programs,parent=load_programs(i,*source)
    z=read(OUT/"data"/f"{s}.json.gz")
    anchor,token=recover(parent,programs)
    installed=anchor
    assert (z["seed"],z["index"],z["initial"],z["menu"],z["source_seed"])==(s,i,token,parent["menu"],parent["seed"])
    book=[]
    events=iter(z["events"])
    steps=Counter()
    stages={}
    examples={}

    def pull(kind):
        e=next(events)
        assert e["kind"]==kind
        return e

    def observed(case,role,p,q=None):
        e=pull("run")
        assert (e["case"],e["role"])==(case,role)
        verify_trace(e,z["worlds"][str(case)],programs,p,q)
        k=len(e["trace"])
        steps.update({"episodes":1,"steps":k,role:1})
        st[role+"_steps"]+=k
        return e

    for w,world in enumerate(C["worlds"]):
        e=pull("cycle")
        assert (e["wave"],e["world"],e["current"],e["book_roots"])==(w,world,token,len(book))
        practice,panel,test=e["practice"],e["panel"],e["held"]
        st=stages[w]=Counter()
        latest=len(installed.layers)-1
        ordinary={r:observed(r,"ordinary",installed) for r in practice}
        pool=[]
        for row in ordinary.values():
            op=questions(row)
            st["ordinary_roots_with_candidate"]+=bool(op)
            st["ordinary_success"]+=row["result"]==3
            if latest>=0:
                st["ordinary_using_adopted"]+=1
                used=any(c[1]==latest for c in switches(row))
                st["ordinary_fired_last_layer"]+=used
                st["ordinary_novel_adopted"]+=used and novel(row)
                if used:
                    examples.setdefault("after_adoption",dict(seed=s,wave=w,token=token,run=witness(row)))
                if token.endswith(":history"):
                    st["ordinary_using_adopted_history"]+=1
                    st["ordinary_fired_new_history"]+=used
            pool.extend(op)
            if (f:=bound_from_success(row,s)) is not None:
                assert normalize(asdict(f))==pull("bound")["fact"]
                assert f.before==3 and f.after is None
                book.append(f)
                st["ordinary_bounds"]+=1
        for k in range(C["questions"]):
            pick=ask(pool,book,s+100*w+k)
            if pick is None:
                break
            q,(a,b)=pick
            claim=pull("question")
            assert claim["query"]==normalize(asdict(q)) and claim["predictions"]==[a,b]
            old=ordinary[q.root]
            assert q not in (f.question for f in book) and old["result"]!=3
            new=observed(q.root,"trial",installed,q)
            fact=check_answer(old,new,q)
            assert pull("answer")["fact"]==normalize(asdict(fact))
            book.append(fact)
            pool=[p for p in pool if p.root!=q.root]
            outcome=relation(new["result"],old["result"])
            st["trial_"+outcome]+=1
            st["trials"]+=1
            n=novel(new)
            st["trial_novel"]+=n
            st["trial_novel_gain"]+=n and outcome=="gain"
            disagree=(a>0)!=(b>0)
            st["question_disagreement"]+=disagree
            st["question_nonzero_gap"]+=a!=b
            ex=dict(seed=s,wave=w,query=claim,old=witness(old),new=witness(new))
            if disagree:
                examples.setdefault("disagreement_trial_"+outcome,ex)
            if n and outcome=="gain":
                examples.setdefault("novel_trial_gain",ex)
        st["fit_facts"]=sum(f.after is not None for f in book)
        st["fit_bounds"]=sum(f.after is None for f in book)
        candidate={m:installed.extend(learn(book,m)) for m in MODES}
        layer=candidate["history"].layers[-1]
        st["history_patterns"]+=sum(p.axis>=11 for p in layer.patterns)
        st["history_specific_stage"]+=any(p.axis>=11 for p in layer.patterns)
        st["history_differs_state"]+=candidate["history"].spec()!=candidate["state"].spec()
        plans={"current":installed,**candidate}
        names={"current":token,**{m:f"{s}:{w}:{m}" for m in MODES}}
        claimed=pull("drafts")
        assert claimed["plans"]=={m:p.spec() for m,p in plans.items()} and claimed["tokens"]==names
        panel_runs={m:[observed(r,"panel_"+m,p) for r in panel] for m,p in plans.items()}
        profile={m:tuple(e["result"] for e in rows) for m,rows in panel_runs.items()}
        bill={m:sum(len(e["trace"]) for e in rows) for m,rows in panel_runs.items()}
        verdict=select(profile,bill,(*MODES,"current"))
        e=pull("adopt")
        assert normalize(verdict)==e["decision"]
        m=verdict["role"]
        installed,token=plans[m],names[m]
        assert token==e["chosen"]
        st["adopt_"+m]+=1
        if m!="current":
            book=[]
            compares=[(r["case"],o["result"],r["result"],switches(r))
                      for r,o in zip(panel_runs[m],panel_runs["current"],strict=True) if r["result"]!=o["result"]]
            examples.setdefault("adopt_"+m,dict(seed=s,wave=w,token=token,results=compares,
                                                   costs=bill,patterns=installed.spec()["layers"][-1]))
        measurements=dict(anchor=anchor,base=plans["current"],installed=installed,**candidate)
        held={m:[observed(r,"held_"+m,p) for r in test] for m,p in measurements.items()}
        for j in range(len(test)):
            rows={m:seq[j] for m,seq in held.items()}
            for m,row in rows.items():
                st["both_"+m]+=row["result"]==3
                st["novel_"+m]+=novel(row)
            primary=rows["history"]
            act_new=[c for c in switches(primary) if c[1]==len(candidate["history"].layers)-1]
            st["held_history_new_layer"]+=bool(act_new)
            st["held_history_feature_fired"]+=any(c[4]>=11 for c in act_new)
            for m in ("base","state","global","anchor"):
                row=rows[m]
                effect=relation(primary["result"],row["result"])
                label="history_vs_"+m
                st[label+"_"+effect]+=1
                st[label+"_trace_change"]+=primary["trace"]!=row["trace"]
                if m=="state" and primary["trace"]!=row["trace"] and effect!="same":
                    examples.setdefault(label+"_"+effect,dict(seed=s,wave=w,old=witness(row),new=witness(primary),
                                                               patterns=candidate["history"].spec()["layers"][-1]))
            st["roots"]+=1
    assert next(events,None) is None and steps==z["counts"] and z["final"]==token
    return dict(seed=s,stages=stages,counts=steps,examples=examples)


def main():
    dst=HERE/"analysis1"
    dst.mkdir()
    m=json.loads((OUT/"start.json").read_bytes())
    e=json.loads((OUT/"exit.json").read_bytes())
    work=jobs()
    assert m["seeds"]==[list(j[:2]) for j in work]
    assert e["code"]==e["parameter_updates"]==0
    assert all(digest(REPO/k)==v for k,v in m["inputs"].items())
    rows=[]
    totals=Counter()
    stages=defaultdict(Counter)
    aggregate=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for r in pool.map(worker,work):
            rows.append(r)
            totals.update(r["counts"])
            for w,t in r["stages"].items():
                stages[w].update(t)
                aggregate.update(t)
    assert totals==e["totals"]
    write(dst/"summary.json",dict(totals=totals,stages=stages,aggregate=aggregate,
                                  input_pins=len(m["inputs"]),lives=len(rows)))
    write(dst/"per_life.json",rows)


if __name__=="__main__":
    main()
