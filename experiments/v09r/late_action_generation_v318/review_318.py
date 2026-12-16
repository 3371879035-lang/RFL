"""Read-only comparison of actual post-wait actions, equal-budget generation, and retention."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import json

from run_318 import (C,HERE,OUT,REPO,ARMS,MODES,WAIT,ACT,Choice,Drive,Layer,Reader,Book,
                     category,choose_questions,compare_new,coverage,digest,effect,fit,
                     hypothesis,jobs,local_pair,marks18,normalize,position,read,recover,
                     rr,select,tested,updated,write)
from audit_296 import physical,relation


def replay(row,world,p,plan,proposals):
    physical(row,world)
    d=Drive(p,plan,proposals)
    trace=rr(row).trace
    for t,v in enumerate(trace):
        assert d.act(t,v.at.x,v.at.base,trace[:t])==v.at.action
    assert row["route"]==normalize(d.route) and row["fork"]==d.base.base.base.core.fork


def describe(row,depth):
    m=marks18(row,depth,"changes")
    q=marks18(row,depth)
    new=bool(m and m[0][1]>=1 and q[-1][3]!=m[0][-1])
    outer=bool(new and m[0][-1] not in row["route"][m[0][0]]["intents"])
    return dict(case=row["case"],outcome=row["result"],actions=m,decisions=q,new=new,other_than_intents=outer)


def worker(job):
    i,s,*args=job
    ps,anchor,initial,proposals,book,history,source=recover(i,*args)
    z=read(OUT/"data"/f"{s}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,s,initial,source)
    installed,token=anchor,initial
    truths={m:[effect(q,q.frame[10]) for q in book.values()] for m in ARMS}
    process={m:Book(history) for m in ARMS}
    trust=.5
    events=iter(z["events"])
    counts,examples=Counter(),{}
    stages={}

    def pull(kind):
        e=next(events)
        assert e["kind"]==kind
        return e

    def readout(root,role,plan):
        e=pull("run")
        assert (e["case"],e["role"])==(root,role)
        replay(e,z["worlds"][str(root)],ps,plan,proposals)
        n=len(e["trace"])
        counts.update({"episodes":1,"steps":n,role:1})
        st[role+"_steps"]+=n
        return e

    for w,world in enumerate(C["worlds"]):
        st=stages[w]=Counter()
        e=pull("cycle")
        assert (e["wave"],e["world"],e["current"],e["prior"])==(w,world,token,len(book))
        dev,practice,panel,held=(e[k] for k in ("dev","practice","panel","held"))
        roots=[r for bank in (dev,practice,panel,held) for r in bank]
        assert len(set(roots))==len(roots) and all(r not in roots for r,_ in book)
        assert tuple(map(len,(dev,practice,panel,held)))==tuple(3*C[k] for k in
                     ("development_each","practice_each","panel_each","held_each"))
        depth=len(installed.layers)
        first,force=installed.script(0),installed.script(1)
        actual,pool={},[]
        for r in dev:
            a=readout(r,"dev_base",installed)
            b=readout(r,"dev_old",force)
            actual[r]=a,b
            f=tested(a,b,depth)
            if f:
                q,action=f
                assert q.slot==1 and action==q.frame[10]
                st["old_reached"]+=1
                st["old_actual_"+relation(b["result"],a["result"])]+=1
                book[q.key]=q
                for m in ARMS:
                    process[m].add(local_pair(q,a,b))
                    truths[m].append(effect(q,action))
                if q.possible():
                    pool.append(q)
        for j,q in enumerate(choose_questions(pool,C["questions"],s+w)):
            a,f=actual[q.root]
            pos=position(q,f)
            rand=s+100*w+j
            p=hypothesis(process["generate"],pos,trust,C,rand)
            plan={"generate":p["action"],"coverage":coverage(process["coverage"],pos,rand)}
            c=pull("question")
            assert normalize(asdict(q))==c["case"] and c["prior"]==normalize(p)
            assert c["actions"]==plan and q.possible()
            shared=len(set(plan.values()))==1
            st["questions"]+=1
            st["choosers_differ"]+=not shared
            done={}
            for m,b in plan.items():
                if b not in done:
                    row=readout(q.root,"test_shared" if shared else "test_"+m,installed.script(1,b))
                    done[b]=(row,*compare_new(a,f,row,depth,b,q))
                row,sample,left,right=done[b]
                assert b in pos.allowed and right.a==q.frame[10]
                truths[m].append(sample)
                process[m].add(left)
                process[m].add(right)
                v0,v1=relation(row["result"],a["result"]),relation(row["result"],f["result"])
                st[m+"_vs_base_"+v0]+=1
                st[m+"_vs_old_"+v1]+=1
                st[m+"_actual_paid"]+=len(row["trace"])
                if v0==v1=="gain":
                    st[m+"_beats_both"]+=1
                    if m=="generate":
                        examples.setdefault("proposal_beats_both",dict(seed=s,wave=w,case=q.root,old=f["result"],
                            base=a["result"],solution=describe(row,depth),
                            old_step=right.left,new_step=right.right,proposal_value=p["val"]))
                if m=="generate":
                    trust=updated(p,category(right.left,right.right))
            y=pull("answer")
            assert y["facts"]=={m:normalize(asdict(done[b][1])) for m,b in plan.items()} and y["trust"]==trust
            st["generate_vs_coverage_trial_"+relation(done[plan["generate"]][0]["result"],
                                                       done[plan["coverage"]][0]["result"])]+=1
        old,info=fit(book.values(),"feedback",C)
        readers={m:Reader(truths[m],C["neighbors"]) for m in ARMS}
        readers["old"]=None
        f=pull("freeze")
        assert f["old"]==asdict(old) and f["info"]==info
        assert f["counts"]=={m:len(r.rows) for m,r in readers.items() if r is not None}
        waiting={m:installed.add(Layer(Choice(WAIT),old,readers[m])) for m in MODES}
        entries={m:[] for m in MODES}
        for r in practice:
            a=readout(r,"ordinary",installed)
            n=readout(r,"entry_first",first)
            fact=tested(a,n,depth)
            bank={}
            if depth:
                name=token.rsplit(":",1)[-1]
                v=describe(a,depth-1)
                st["ordinary_use_"+name]+=1
                st["ordinary_novel_"+name]+=v["new"]
                st["ordinary_wait_"+name]+=bool(v["decisions"] and v["decisions"][0][4]==WAIT)
                if v["new"]:
                    examples.setdefault("retained_novel_"+name,dict(seed=s,wave=w,token=token,**v))
            st["ordinary_both"]+=a["result"]==3
            for m,p in waiting.items():
                row=bank[m]=readout(r,"entry_"+m,p)
                if fact:
                    q,b=fact
                    o=marks18(n,depth)[0]
                    assert q.slot==0 and b==q.frame[10]
                    assert marks18(row,depth)[0]==(*o[:4],WAIT,None)
                    entries[m].append(replace(q,results=(*q.results[:2],row["result"])))
                    d=describe(row,depth)
                    st[m+"_wait_action"]+=bool(d["actions"])
                    st[m+"_wait_novel"]+=d["new"]
                    st[m+"_wait_outside_intents"]+=d["other_than_intents"]
                else:
                    assert row["trace"]==a["trace"] and row["result"]==a["result"]
            p=bank["generate"]
            d=describe(p,depth)
            st["practice_measured"]+=fact is not None
            for m in ("old","coverage"):
                g=relation(p["result"],bank[m]["result"])
                st["practice_generate_vs_"+m+"_"+g]+=1
                if d["new"] and g=="gain":
                    st["practice_novel_gain_vs_"+m]+=1
                    examples.setdefault("practice_novel_gain_vs_"+m,dict(seed=s,wave=w,old=a["result"],
                                          control=describe(bank[m],depth),learned=d))
        plans={"current":installed}
        for m in MODES:
            model,_=fit(entries[m],"state",C)
            plans[m]=installed.add(Layer(model,old,readers[m]))
        names={"current":token,**{m:f"{s}:{w}:{m}" for m in MODES}}
        d=pull("drafts")
        assert d["plans"]=={m:p.spec() for m,p in plans.items()} and d["tokens"]==names
        panel0={m:[readout(r,"panel_"+m,p) for r in panel] for m,p in plans.items()}
        res={m:tuple(r["result"] for r in rr0) for m,rr0 in panel0.items()}
        costs={m:sum(len(r["trace"]) for r in rr0) for m,rr0 in panel0.items()}
        h=select(res,costs,(*MODES,"current"))
        a=pull("adopt")
        assert a["decision"]==normalize(h)
        m=h["role"]
        installed,token=plans[m],names[m]
        assert a["chosen"]==token
        st["adopt_"+m]+=1
        if m!="current":
            book={}
            truths={k:[] for k in ARMS}
            examples.setdefault("adopt_"+m,dict(seed=s,wave=w,token=token,cost=costs,
                outcome_changes=[dict(old=x["result"],**describe(y,depth))
                                 for x,y in zip(panel0["current"],panel0[m],strict=True) if x["result"]!=y["result"]]))
        tests={m:[readout(r,"held_"+m,p) for r in held] for m,p in
               dict(anchor=anchor,base=plans["current"],installed=installed,**{m:plans[m] for m in MODES}).items()}
        for r in zip(*tests.values(),strict=True):
            row=dict(zip(tests,r,strict=True))
            st["held"]+=1
            g=row["generate"]
            v=describe(g,depth)
            for m,ref in row.items():
                st["both_"+m]+=ref["result"]==3
                if m!="generate":
                    direction=relation(g["result"],ref["result"])
                    st["held_generate_vs_"+m+"_"+direction]+=1
                    st["held_generate_vs_"+m+"_trace_change"]+=g["trace"]!=ref["trace"]
                    if v["new"] and direction=="gain" and m in ("old","coverage"):
                        st["held_novel_gain_vs_"+m]+=1
                if m in MODES:
                    q=describe(ref,depth)
                    st["held_novel_"+m]+=q["new"]
                    st["held_wait_"+m]+=bool(q["decisions"] and q["decisions"][0][4]==WAIT)
                    st["held_acted_after_wait_"+m]+=bool(q["actions"] and q["actions"][0][1]>=1)
    assert next(events,None) is None and z["counts"]==counts and z["final"]==token
    return dict(seed=s,stages=stages,counts=counts,examples=examples)


def main():
    dest=HERE/"analysis1"
    dest.mkdir()
    x=json.loads((OUT/"exit.json").read_bytes())
    p=json.loads((OUT/"start.json").read_bytes())
    work=jobs()
    assert x["code"]==x["parameter_updates"]==0 and p["seeds"]==[list(j[:2]) for j in work]
    assert all(digest(REPO/k)==v for k,v in p["inputs"].items())
    all_rows=[]
    counts,aggregate=Counter(),Counter()
    stages=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for r in pool.map(worker,work):
            all_rows.append(r)
            counts.update(r["counts"])
            for w,s in r["stages"].items():
                stages[w].update(s)
                aggregate.update(s)
    assert counts==x["totals"]
    write(dest/"summary.json",dict(lives=len(all_rows),physical=counts,pins=len(p["inputs"]),
                                  aggregate=aggregate,stages=stages))
    write(dest/"per_life.json",all_rows)


if __name__=="__main__":
    main()
