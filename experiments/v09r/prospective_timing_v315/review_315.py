"""Reproduce pre-action reads and verify that choices refer to real continuations."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import json

from run_315 import (C,HERE,OUT,REPO,Drive,Runtime,Choice,BASE,NOW,WAIT,METHODS,
                     Risk,experience,ask,learn,draft_plans,mark,real_case,verify_wait,
                     digest,jobs,normalize,read,rr,recover,select,write)
from audit_296 import physical,relation


def replay(row,spec,programs,plan,proposals):
    physical(row,spec)
    d=Drive((Runtime(p) for p in programs),plan,proposals)
    trace=rr(row).trace
    for t,v in enumerate(trace):
        assert d.act(t,v.at.x,v.at.base,trace[:t])==v.at.action
    assert normalize(d.log)==row["route"] and d.base.core.fork==row["fork"]


def leaf(run,idx):
    return dict(case=run["case"],result=run["result"],decision=mark(run,idx),change=mark(run,idx,"timed"))


def imm(row,t):
    s=row["trace"][t]
    return bool(s["at"]["x"][-1] & (int(s["missed"])+2*int(s["damaged"])))


def person(job):
    i,s,*source=job
    programs,anchor,initial,proposals,warm,parent=recover(i,*source)
    raw=read(OUT/"data"/f"{s}.json.gz")
    assert (raw["seed"],raw["index"],raw["warm_points"],raw["source_seed"],raw["initial"])==(s,i,len(warm),parent,initial)
    assert raw["proposals"]==normalize([[asdict(p) for p in q.patterns] for q in proposals])
    installed,token=anchor,initial
    history=list(warm)
    records={}
    events=iter(raw["events"])
    counts=Counter()
    stages={}
    examples={}

    def pull(kind):
        d=next(events)
        assert d["kind"]==kind
        return d

    def observed(root,label,plan):
        e=pull("run")
        assert (e["case"],e["role"])==(root,label)
        replay(e,raw["worlds"][str(root)],programs,plan,proposals)
        n=len(e["trace"])
        counts.update({label:1,"steps":n,"episodes":1})
        st[label+"_steps"]+=n
        return e

    for w,world in enumerate(C["worlds"]):
        st=stages[w]=Counter()
        z=pull("cycle")
        assert (z["wave"],z["world"],z["current"],z["case_roots"],z["ordinary_points"])==(w,world,token,len(records),len(history))
        assert len(set(z["practice"]))==3*C["ordinary_each"]
        assert len(set(z["panel"]))==3*C["panel_each"]
        assert len(set(z["held"]))==3*C["held_each"]
        now,wait=installed.add("fixed_now",Choice(NOW)),installed.add("fixed_wait",Choice(WAIT))
        depth=len(installed.layers)
        actual,pool={},{}
        for root in z["practice"]:
            a=observed(root,"ordinary",installed)
            n=observed(root,"scheduled_now",now)
            actual[root]=(a,n)
            st["ordinary_success"]+=a["result"]==3
            if depth:
                name=installed.layers[-1].method
                st["ordinary_using_"+name]+=1
                if (d:=mark(a,depth-1)) is not None:
                    st[f"ordinary_{name}_pick_{d[3]}"]+=1
                v=mark(a,depth-1,"timed")
                if v:
                    st["ordinary_acted_"+name]+=1
                    examples.setdefault("new_ordinary_"+name,dict(seed=s,wave=w,token=token,**leaf(a,depth-1)))
                    if d[3]==WAIT:
                        examples.setdefault("new_ordinary_wait",dict(seed=s,wave=w,token=token,method=name,**leaf(a,depth-1)))
            history.extend(experience(a))
            if (f:=real_case(a,n,depth)) is not None:
                records[root]=f
                y0,y1,_=f.results
                st["prospective_pairs"]+=1
                st["now_vs_original_"+relation(y1,y0)]+=1
                st["now_spoiled_both"]+=y0==3 and y1!=3
                st["both_succeeded_at_proposal"]+=y0==y1==3
                st["pairs_no_step_loss_original"]+=not imm(a,f.x[0])
                if f.possible():
                    pool[root]=f
        risk=Risk(history,C["neighbors"])
        for k in range(C["questions"]):
            v=ask(records.values(),pool.values(),risk,C,s+100*w+k)
            if v is None:
                break
            q,pred=v
            a,n=actual[q.root]
            e=pull("question")
            assert normalize(asdict(q))==e["case"] and tuple(e["predictions"])==pred
            assert imm(a,q.x[0])==e["ordinary_lost"] and q.possible()
            assert risk.read(q.x,q.original,q.root)==e["risk"]
            st["questions"]+=1
            st["question_disagreement"]+=pred[0]!=pred[1]
            st["question_draft_failure_on_old_both"]+=q.results[0]==3
            st["question_no_original_step_loss"]+=not e["ordinary_lost"]
            st["question_original_fails"]+=q.results[0]!=3
            st["question_draft_fails"]+=q.results[1]!=3
            h=observed(q.root,"trial_wait",wait)
            hit=verify_wait(a,n,h,depth)
            records[q.root]=f=replace(q,results=(*q.results[:2],h["result"]))
            r=pull("answer")
            assert r["case"]==normalize(asdict(f)) and r["deferred"]==normalize(hit)
            del pool[q.root]
            st["deferred_actually_acted"]+=hit is not None
            st["deferred_changed_action"]+=hit is not None and hit[-1]!=q.candidate
            st["wait_vs_now_"+relation(h["result"],n["result"])]+=1
            st["wait_vs_original_"+relation(h["result"],a["result"])]+=1
            ex=dict(seed=s,wave=w,old=a["result"],now=leaf(n,depth),wait=leaf(h,depth),risk=e["risk"],
                    readouts=e["predictions"])
            if hit is not None and relation(h["result"],n["result"])=="gain" and relation(h["result"],a["result"])=="gain":
                examples.setdefault("wait_beats_both",ex)
            if q.results[0]==3 and hit is not None and h["result"]==3:
                examples.setdefault("corrected_spoiled",ex)
            if hit is not None and relation(h["result"],a["result"])=="loss":
                examples.setdefault("waiting_loss",ex)
        p,scores=learn(records.values(),risk,C)
        drafts=draft_plans(installed,p,risk)
        plans={"current":installed,**drafts}
        names={"current":token,**{k:f"{s}:{w}:{k}" for k in METHODS}}
        e=pull("drafts")
        assert e["plans"]=={k:v.spec() for k,v in plans.items()} and e["tokens"]==names and e["info"]==scores
        st["conditional_state"]+=p["state"].axis is not None
        st["conditional_risk"]+=p["risk"].axis is not None
        st["risk_as_condition"]+=p["risk"].axis==11
        st["risk_choice_differs"]+=p["risk"]!=p["state"]
        panel={name:[observed(r,"panel_"+name,plan) for r in z["panel"]] for name,plan in plans.items()}
        profiles={name:tuple(r["result"] for r in rows) for name,rows in panel.items()}
        cost={name:sum(len(r["trace"]) for r in rows) for name,rows in panel.items()}
        result=select(profiles,cost,(*METHODS,"current"))
        e=pull("adopt")
        assert e["decision"]==normalize(result)
        name=result["role"]
        installed,token=plans[name],names[name]
        assert token==e["chosen"]
        st["adopt_"+name]+=1
        if name!="current":
            records={}
            examples.setdefault("adopt_"+name,dict(seed=s,wave=w,token=token,cost=cost,rule=asdict(p[name]),
                changes=[dict(old=a["result"],**leaf(b,depth)) for a,b in zip(panel["current"],panel[name],strict=True)
                         if a["result"]!=b["result"]]))
        held={name:[observed(r,"held_"+name,plan) for r in z["held"]]
              for name,plan in dict(anchor=anchor,base=plans["current"],installed=installed,**drafts).items()}
        for rows in zip(*held.values(),strict=True):
            q=dict(zip(held,rows,strict=True))
            st["held"]+=1
            for name,e in q.items():
                st["both_"+name]+=e["result"]==3
                if name!="risk":
                    st[f"risk_vs_{name}_"+relation(q["risk"]["result"],e["result"])]+=1
                if name in METHODS:
                    d=mark(e,depth)
                    a=mark(e,depth,"timed")
                    if d is not None:
                        st[f"held_{name}_mode_{d[3]}"]+=1
                        if a is not None:
                            st[f"held_{name}_acted_{d[3]}"]+=1
                        if name=="risk" and p["risk"].axis==11:
                            st["held_risk_condition_called"]+=1
                    if name=="risk" or name=="state":
                        st[f"{name}_trace_diff_base"]+=e["trace"]!=q["base"]["trace"]
            st["risk_vs_state_trace_different"]+=q["risk"]["trace"]!=q["state"]["trace"]
    assert next(events,None) is None and counts==raw["counts"] and raw["final"]==token
    return dict(seed=s,stages=stages,counts=counts,examples=examples)


def main():
    target=HERE/"analysis1"
    target.mkdir()
    p=json.loads((OUT/"start.json").read_bytes())
    x=json.loads((OUT/"exit.json").read_bytes())
    work=jobs()
    assert x["code"]==x["parameter_updates"]==0 and p["seeds"]==[list(j[:2]) for j in work]
    assert all(digest(REPO/k)==v for k,v in p["inputs"].items())
    people=[]
    counts,aggregate=Counter(),Counter()
    stages=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for row in pool.map(person,work):
            people.append(row)
            counts.update(row["counts"])
            for w,st in row["stages"].items():
                stages[w].update(st)
                aggregate.update(st)
    assert counts==x["totals"]
    write(target/"summary.json",dict(lives=len(people),inputs=len(p["inputs"]),physical=counts,
                                   stages=stages,aggregate=aggregate))
    write(target/"per_life.json",people)


if __name__=="__main__":
    main()
