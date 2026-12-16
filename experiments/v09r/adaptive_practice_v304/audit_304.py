"""Check that each next question and each learned action uses only acquired real evidence."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json

from run_304 import (HERE,REPO,addr,digest,donor_book,existed,normalize,open_questions,
                     read_opening,readfirst,snapshot,study,write)
from audit_296 import physical,relation
from audit_303_wire import Arena,decisions
from rfl_adaptive_practice import Second,SparsePractice


def inspect(job):
    seed,i,source,prior,c,donor=job
    with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
        record=json.load(f)
    assert (record["seed"],record["index"],record["previous_seed"])==(seed,i,prior["previous_seed"])
    tape=Arena(record)
    rebuilt=study(tape,seed,i,source,prior,c,donor)
    assert normalize(rebuilt)=={k:v for k,v in record.items() if k!="worlds"}
    assert not tape.ordered and all(not q for q in tape.by_root.values())
    _,h,older_first,older_tail=existed(source,prior,c,donor)
    arms=c["arms"]
    rates={a:Counter() for a in arms}
    shared=Counter()
    ordinary,openings,initial={}, {}, {}
    state={}
    queries,results,last={}, {}, {}
    held=defaultdict(dict)
    gate=defaultdict(dict)
    examples=[]
    into_real_questions=[]
    for e in record["events"]:
        key,x=e["kind"],e.get("case")
        a=e.get("arm","shared")
        if key=="run":
            physical(e,record["worlds"][str(x)])
            r=e["role"]
            t,u=decisions(e)
            if r.startswith("held"):
                held[x][a,r]=e,t,u
            else:
                for g in (rates.values() if a=="shared" else (rates[a],)):
                    g["learning_steps"]+=len(e["trace"])
                    if r.startswith("ordinary"):
                        for n in c["step_landmarks"]:
                            g[f"both_within_{n}"]+=e["result"]==3 and g["learning_steps"]<=n
            if r=="ordinary_basis":
                ordinary[x]=e
            elif r in ("probe_open","probe_tail"):
                assert a in queries
                results[a]=e
            elif r=="ordinary_after":
                rates[a]["deployed_live_second_change"]+=bool(u and u["action"]!=u["base"])
        elif key=="reached":
            o=addr(h,ordinary[x])
            assert e["opening"]==normalize(asdict(o))
            f=readfirst(x,o,o.was,ordinary[x]["result"],ordinary[x])
            assert e["receipt"]==normalize(asdict(f))
            openings[x]=o
            initial[x]=f
        elif key=="budget":
            count=e["count"]
            assert set(e["roots"])==set(initial)
            shared["conditionally_reached"]+=len(initial)
            shared["paid_capacity_per_arm"]+=count
            for m in arms:
                state[m]=dict(first=[*older_first,*initial.values()],tails=list(older_tail),
                              alive={(x,v.where.tried):v for x,v in initial.items()},seen=set(),
                              singles={(x,v.where.tried):ordinary[x] for x,v in initial.items()})
        elif key=="question":
            g=rates[a]
            p=e["proposal"]
            v=state[a]
            x,u,w=(p[k] for k in ("root","first","second"))
            assert e["slot"]==g["paid"] and x in e["alternatives"]["window"] and p["opening"]==normalize(asdict(openings[x]))
            marker=x,u,w
            assert marker not in v["seen"]
            if w is None:
                assert (x,u) not in v["alive"]
                g["opening_questions"]+=1
            else:
                f=v["alive"][x,u]
                assert f.response is not None and w!=f.response.base_action
                g["tail_questions"]+=1
            roots={r.root for r in v["first"]}
            assert set(e["reading"]["prior_roots"])<=roots-{x}
            assert set(e["decision_before"]["origin"])<=roots
            g["positive_projected_impact"]+=e["reading"]["impact"]>0.
            g["not_same_data_menu"]+=p!=e["alternatives"]["ordered"]
            g["not_same_data_greedy"]+=p!=e["alternatives"]["greedy"]
            if a in last:
                prev=last[a]
                q=prev["proposal"]
                chained=q["root"]==x and q["first"]==u and q["second"] is None and w is not None
                g["new_real_opening_immediately_queried"]+=chained
                if chained and a=="inquiry" and p!=e["alternatives"]["greedy"] and len(into_real_questions)<3:
                    into_real_questions.append(dict(type="opened_actual_branch_then_asked",previous=prev,current=e))
                if a=="inquiry" and q["second"] is not None and g["causal_tail_comparisons"]<2:
                    f=SparsePractice(v["first"],v["tails"],c["neighbors"])
                    omitted=SparsePractice(v["first"],v["tails"][:-1],c["neighbors"])
                    # The actual eligible menu does not change. Remove only the last real terminal reply.
                    legal=[s for r in e["alternatives"]["window"] for s in open_questions(r,openings[r],f)]
                    values=[(s,omitted.ask(s)) for s in legal]
                    other=normalize(asdict(max(values,key=lambda p:(p[1]["impact"],p[1]["benefit"]))[0]))
                    changes=p!=other
                    g["causal_tail_comparisons"]+=1
                    g["last_reply_changes_next_question"]+=changes
                    if changes:
                        into_real_questions.append(dict(type="tail_reply_changes_next_question",previous=prev,
                                                        next=e,without_answer=other))
            queries[a]=e
            v["seen"].add(marker)
        elif key=="received":
            p=e["proposal"]
            x,u,w=(p[k] for k in ("root","first","second"))
            q=queries.pop(a)
            p_run=results.pop(a)
            v=state[a]
            o=openings[x]
            assert q["proposal"]==p and p_run["case"]==x
            if w is None:
                b=ordinary[x]
                assert b["trace"][:o.tick]==p_run["trace"][:o.tick]
                f=readfirst(x,o,u,b["result"],p_run)
                v["first"].append(f)
                v["alive"][x,u]=f
                v["singles"][x,u]=p_run
                result=f
                base=b["result"]
                rates[a]["ended_before_tail"]+=f.response is None
            else:
                f=v["alive"][x,u]
                assert v["singles"][x,u]["trace"][:o.tick+1]==p_run["trace"][:o.tick+1]
                assert p_run["trace"][o.tick+1]["at"]["action"]==w
                result=Second(x,f.response,w,f.ending,p_run["result"])
                v["tails"].append(result)
                base=f.ending
            assert e["receipt"]==normalize(asdict(result))
            g=rates[a]
            g["real_"+relation(result.ending,base)]+=1
            g["paid"]+=1
            f,b=q["decision_before"],e["decision_after"]
            g["changed_immediate_opening_advice"]+=f["action"]!=b["action"]
            g["changed_continuation_advice"]+=f["continue_"]!=b["continue_"]
            last[a]=e
        elif key=="selection":
            p=e["decision"]
            phase=e["phase"]
            gate[a][phase]=p
            rates[a][phase+"_"+p["role"]]+=1
    assert not queries and not results
    assert set(held).isdisjoint(ordinary) and all(rates[a]["paid"]==count for a in arms)
    for a,g in rates.items():
        v=state[a]
        g["topics_reached"]=len({x for x,_,_ in v["seen"]})
        g["retained_new"]=gate[a]["whole"]["role"]=="new" and gate[a]["recheck"]["role"]=="current"
    for x,items in held.items():
        bench=items["shared","held_incumbent"][0]
        shared["incumbent_both"]+=bench["result"]==3
        shared["first_only_both"]+=items["shared","held_first"][0]["result"]==3
        for a,g in rates.items():
            p,u,v=items[a,"held_proposal"]
            live,r,s=items[a,"held_live"]
            g["draft_both"]+=p["result"]==3
            g["live_both"]+=live["result"]==3
            if u:
                cov=u["proposal"]["coverage"]
                g["unresolved_value_mass"]+=sum(q[1] for q in cov)
                g["actually_second_edit"]+=bool(v and v["action"]!=v["base"])
            if g["retained_new"]:
                assert live["trace"]==p["trace"]
                g["retained_actual_second_change"]+=bool(v and v["action"]!=v["base"])
            for m in arms:
                other,b,w=items[m,"held_proposal"]
                changed=False
                assert bool(u)==bool(b)
                if u:
                    assert b["opening"]==u["opening"]
                    if u["action"]==b["action"]:
                        if v:
                            assert w and v["frame"]==w["frame"]
                            changed=v["action"]!=w["action"]
                        else:
                            assert not w
                    else:
                        changed=True
                if changed:
                    tag=relation(p["result"],other["result"])
                    g["draft_changes_vs_"+m]+=1
                    g["draft_changes_vs_"+m+"_"+tag]+=1
                    if a=="inquiry" and tag!="same" and g["retained_new"] and len(examples)<4:
                        examples.append(dict(case=x,compare=m,outcome=tag,result=p["result"],other=other["result"],
                                             incumbent=bench["result"],opening=u,response=v,other_opening=b,
                                             other_response=w,whole=gate[a]["whole"],recheck=gate[a]["recheck"]))
                else:
                    assert p["trace"]==other["trace"]
                g["live_vs_"+m+"_"+relation(live["result"],items[m,"held_live"][0]["result"])]+=1
    return dict(seed=seed,index=i,source=prior["source"],shared=shared,arms=rates,
                examples=examples,practice_witnesses=into_real_questions,totals=record["totals"])


def main():
    out=HERE/"analysis1"
    out.mkdir()
    m=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=m["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in m["inputs"].items())
    seeds,prior,catalog,_,_=snapshot(c)
    assert seeds==m["sources"] and prior==m["prior"]
    donors={a:donor_book(catalog,a) for a in {p["ancestor"] for p in prior}}
    jobs=[(c["seed_start"]+i,i,seeds[x["source"]],x,c,donors[x["ancestor"]]) for i,x in enumerate(prior)]
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{e[0]}.json.gz" for e in jobs}
    total,shared=Counter(),Counter()
    arms=defaultdict(Counter)
    per=[]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for x in pool.map(inspect,jobs):
            total.update(x.pop("totals"))
            shared.update(x["shared"])
            for a,g in x["arms"].items():
                arms[a].update(g)
            per.append(x)
            if len(per)%30==0:
                print(len(per),"lives reconciled",flush=True)
    assert total==end["totals"]
    summary=dict(lives=len(per),shared=shared,arms=arms,totals=total)
    write(out/"summary.json",summary)
    write(out/"per_life.json",per)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
