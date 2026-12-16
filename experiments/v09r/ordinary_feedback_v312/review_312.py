"""Audit who actually ran, the unknown labels, and full-policy effect under equal paid queries."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from run_312 import (C,OLD311,OUT,REPO,V311,HERE,Choice,MODES,atomic,enter,read_fact,read,
                     readouts,digest,normalize,select,write,questions)
from run_311 import known
from review_311 import check_fork
from audit_296 import physical,relation
from rfl_recurrence import subset_value


def warm(parent):
    n=len(parent["menu"])
    ledger={q["root"]:read_fact(q) for q in parent["archive"]}
    model=Choice(0)
    token="inherited"
    for e in parent["events"]:
        k=e["kind"]
        if k=="run" and e["role"]=="ordinary" and e["fork"]:
            enter(ledger,atomic(e,n))
        elif k=="answer":
            enter(ledger,read_fact(e["fact"]))
        elif k=="models":
            values=e["models"]
        elif k=="adopt":
            model=Choice(**values[e["decision"]["role"]])
            token=e["chosen"]
    assert token==parent["final"]
    return ledger,model,token


def held_status(rows,n,stats,s,w,r,witness):
    members=[rows["member_"+str(i)] for i in range(n)]
    actual=known(members)
    y=[k["result"] for k in members]
    for name,k in rows.items():
        stats["both_"+name]+=k["result"]==3
        if actual is None:
            assert k["fork"] is None and k["trace"]==members[0]["trace"] and k["result"]==y[0]
        else:
            assert k["fork"]["view"]==list(actual.frame)
            m=k["fork"]["member"]
            assert k["trace"]==members[m]["trace"] and k["result"]==y[m]
    stats["held"]+=1
    stats["held_fork"]+=actual is not None
    stats["at_least_one_member_both"]+=3 in y
    primary=rows["all"]
    for name in ("pairs","no_success","member_0","installed"):
        b=rows[name]
        effect=relation(primary["result"],b["result"])
        a=f"all_vs_{name}"
        stats[a+"_"+effect]+=1
        if not actual:
            continue
        p,m=primary["fork"]["member"],b["fork"]["member"]
        stats[a+"_changed_member"]+=p!=m
        stats[a+"_changed_trajectory"]+=primary["trace"]!=b["trace"]
        stats[a+"_nondefault_gain"]+=p!=0 and p!=m and effect=="gain"
        stats[a+"_returned_to_successful_origin"]+=p==0 and m!=0 and y[0]==3 and effect=="gain"
        if name in ("pairs","no_success") and p!=m:
            example=dict(seed=s,wave=w,root=r,all=primary["fork"],control=b["fork"],outcomes=y)
            witness.setdefault(a+"_"+effect,example)
            if p!=0 and effect=="gain":
                witness.setdefault(a+"_nondefault_gain",example)
    have=any(subset_value(rows["pairs"]["result"],v)>0 for v in y)
    stats["available_gain_vs_pairs"]+=have
    stats["actually_found_gain_vs_pairs"]+=have and subset_value(rows["pairs"]["result"],primary["result"])>0


def inspect(job):
    i,s=job
    z=read(OUT/"data"/f"{s}.json.gz")
    parent=read(V311/"run1/data"/f"{OLD311['seed_start']+i}.json.gz")
    assert (z["index"],z["seed"],z["source_seed"])==(i,s,parent["seed"])
    assert z["menu"]==parent["menu"] and z["source_roles"]==parent["original_roles"]
    ledger,current,token=warm(parent)
    assert z["initial"]==token and z["original_v310_pairs"]==len(parent["archive"])
    assert z["warm"]==normalize(list(map(asdict,ledger.values())))
    n=len(z["menu"])
    totals=Counter()
    by_wave={}
    witnesses={}
    for e in z["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            assert e["world"]==C["worlds"][w] and e["current"]==token
            by_wave[w]=stats=Counter()
            ordinary,trial={},[]
            panels,held=defaultdict(list),defaultdict(dict)
        elif k=="run":
            r,role=e["case"],e["role"]
            physical(e,z["worlds"][str(r)])
            totals.update({"episodes":1,"steps":len(e["trace"]),role:1})
            stats["held_steps" if role.startswith("held_") else "panel_steps" if role.startswith("panel_")
                  else "practice_steps"]+=len(e["trace"])
            if role=="ordinary":
                check_fork(e,current)
                ordinary[r]=e
                stats["ordinary_successes"]+=e["result"]==3
                f=atomic(e,n)
                if f:
                    assert f.outcomes.count(None)==n-1
                    enter(ledger,f)
                    stats["ordinary_new_partial_rows"]+=1
                    stats["ordinary_success_partial_rows"]+=3 in f.outcomes
                    stats["alternate_ordinary_success"]+=3 in f.outcomes[1:]
                if token.startswith(f"{s}:") and token.endswith(":all"):
                    stats["retained_all_ordinary"]+=1
                    stats["retained_all_alternate"]+=bool(e["fork"] and e["fork"]["member"]!=0)
            elif role=="trial":
                trial.append(e)
            elif role.startswith("panel_"):
                check_fork(e,models[role[6:]])
                panels[role[6:]].append(e)
            elif role.startswith("held_"):
                name=role[5:]
                value=Choice(int(name[-1])) if name.startswith("member_") else current if name=="installed" else models[name]
                check_fork(e,value)
                held[r][name]=e
                if len(held[r])==n+4:
                    held_status(held[r],n,stats,s,w,r,witnesses)
        elif k=="questions":
            p,q=readouts(ledger,n,C,("pairs","all"))
            assert e["choices"]=={k:asdict(v) for k,v in p.items()} and e["info"]==q
            paired=tuple(v for v in ledger.values() if v.complete)
            ordered=questions(ordinary,paired,p["pairs"],p["all"],C["question_roots"],s+w)
            assert e["cases"]==list(ordered)
            waiting=iter(ordered)
            stats["paid_failure_roots"]+=len(ordered)
        elif k=="answer":
            r=e["case"]
            assert r==next(waiting) and ordinary[r]["result"]!=3
            first=ordinary[r]["fork"]
            assert e["reused"]==first["member"]
            variants={t["fork"]["member"]:t for t in trial}
            assert len(variants)==len(trial)==n-1 and first["member"] not in variants
            variants[first["member"]]=ordinary[r]
            for j,v in variants.items():
                assert v["case"]==r
                check_fork(v,Choice(j))
                assert all(v["fork"][k]==first[k] for k in ("tick","view","actions"))
            p=known([variants[j] for j in range(n)])
            fact=read_fact(e["fact"])
            assert p.root==fact.root and p.frame==fact.frame and p.outcomes==fact.outcomes
            assert not ledger[r].complete
            enter(ledger,fact)
            stats["new_paid_with_original_both"]+=fact.outcomes[0]==3
            trial.clear()
        elif k=="models":
            assert next(waiting,None) is None and trial==[]
            p,q=readouts(ledger,n,C)
            models={"current":current,**p}
            tokens=e["tokens"]
            assert e["choices"]=={k:asdict(v) for k,v in models.items()} and e["info"]==q
            assert tokens["current"]==token
            stats["complete_roots_at_fit"]=q["all"]["complete"]
            stats["partial_roots_at_fit"]=q["all"]["partial"]
            stats["real_success_partial_at_fit"]=q["all"]["success"]
            stats["all_rule_differs_from_pairs"]+=p["all"]!=p["pairs"]
            stats["success_changes_rule"]+=p["all"]!=p["no_success"]
            for name,m in p.items():
                stats["conditional_"+name]+=m.axis is not None
        elif k=="adopt":
            d=e["decision"]
            vals={name:tuple(q["result"] for q in rs) for name,rs in panels.items()}
            costs={name:sum(len(q["trace"]) for q in rs) for name,rs in panels.items()}
            assert normalize(select(vals,costs,d["priority"]))==d
            chosen=d["role"]
            current,token=models[chosen],tokens[chosen]
            assert token==e["chosen"]
            stats["adopt_"+chosen]+=1
            if chosen in MODES:
                witnesses.setdefault("adopt_"+chosen,dict(seed=s,wave=w,choice=e,model=asdict(current)))
    assert token==z["final"] and totals==z["counts"]
    # Sums in stage summaries have different meanings from distinct factual roots.
    final_memory=dict(complete=sum(f.complete for f in ledger.values()),
                      partial=sum(not f.complete for f in ledger.values()),
                      partial_both=sum(not f.complete and 3 in f.outcomes for f in ledger.values()),
                      partial_alternate_both=sum(not f.complete and 3 in f.outcomes[1:] for f in ledger.values()))
    return dict(seed=s,phases=by_wave,counts=totals,witnesses=witnesses,final_memory=final_memory)


def main():
    save=HERE/"analysis1"
    save.mkdir()
    m=json.loads((OUT/"start.json").read_bytes())
    e=json.loads((OUT/"exit.json").read_bytes())
    assert e["code"]==e["parameter_updates"]==0 and all(digest(REPO/f)==v for f,v in m["inputs"].items())
    rows=[]
    total=Counter()
    distinct=Counter()
    by_wave=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for z in pool.map(inspect,m["seeds"]):
            rows.append(z)
            total.update(z["counts"])
            distinct.update(z["final_memory"])
            for w,v in z["phases"].items():
                by_wave[w].update(v)
    assert total==e["totals"]
    write(save/"summary.json",dict(lives=len(rows),inputs=len(m["inputs"]),totals=total,
                                   phases=by_wave,distinct_final_facts=distinct))
    write(save/"per_life.json",rows)


if __name__=="__main__":
    main()
