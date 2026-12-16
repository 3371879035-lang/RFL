"""Check paired executions, scope questions, learned reads, and real policy retention."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from run_319 import (ARMS,MODES,C,HERE,OUT,REPO,Choice,Drive,Layer,ScopeReader,WAIT,ACT,
                     compare_new,digest,effect,fit,fit_entry,freeze,jobs,marks18,normalize,
                     question,read,recover,rr,select,tested,write)
from rfl_feedback_reconsideration_v316 import KEEP,process
from audit_296 import physical,relation


def replay(row,p,plan,proposals,world):
    physical(row,world)
    d=Drive(p,plan,proposals)
    path=rr(row).trace
    for t,v in enumerate(path):
        assert d.act(t,v.at.x,v.at.base,path[:t])==v.at.action
    assert normalize(d.route)==row["route"] and d.base.base.base.core.fork==row["fork"]


def leaf(row,i):
    ds=marks18(row,i)
    a=marks18(row,i,"changes")
    return dict(case=row["case"],result=row["result"],reads=ds,edits=a,
                novel=bool(a and a[0][1]>0 and a[0][3]!=ds[-1][3]))


def postread(row,depth,no_signal,late):
    d=marks18(row,depth)
    if len(d)<2:
        return None
    t,_,a,old,m,b=d[1]
    x=(*row["trace"][t]["at"]["x"],a,old,*process((d[0][0],*d[0][2:4]),row["trace"][:t]))
    p=no_signal.choose(x)
    mode=ACT if p is not None else WAIT if late.read(x)==WAIT else KEEP
    return (mode,p),(m,b)


def worker(job):
    i,s,*args=job
    ps,anchor,initial,proposals,book,support,parent=recover(i,*args)
    archive=read(OUT/"data"/f"{s}.json.gz")
    assert (archive["seed"],archive["index"],archive["initial"],archive["source_seed"])==(s,i,initial,parent)
    models={m:ScopeReader(support) for m in ARMS}
    installed,token=anchor,initial
    events=iter(archive["events"])
    counts,examples=Counter(),{}
    stages={}

    def pull(kind):
        x=next(events)
        assert x["kind"]==kind
        return x

    def run(r,role,plan):
        e=pull("run")
        assert (e["case"],e["role"])==(r,role)
        replay(e,ps,plan,proposals,archive["worlds"][str(r)])
        n=len(e["trace"])
        counts.update({role:1,"episodes":1,"steps":n})
        st[role+"_steps"]+=n
        return e

    for w,world in enumerate(C["worlds"]):
        st=stages[w]=Counter()
        e=pull("cycle")
        assert (e["wave"],e["world"],e["token"],e["prior"])==(w,world,token,len(book))
        dev,practice,panel,held=(e[k] for k in ("dev","practice","panel","held"))
        roots=[r for bank in (dev,practice,panel,held) for r in bank]
        assert len(set(roots))==len(roots) and not any(r in roots for r,_ in book)
        depth=len(installed.layers)
        early,second=installed.script(0),installed.script(1)
        actual,pool={},{}
        for r in dev:
            a=run(r,"dev_base",installed)
            f=run(r,"dev_old",second)
            actual[r]=a,f
            if (obs:=tested(a,f,depth)) is not None:
                q,b=obs
                assert q.slot==1 and q.frame[10]==b
                book[q.key]=q
                for m in ARMS:
                    models[m].add(effect(q,b))
                if q.possible():
                    pool[r]=q
                st["dev_reached"]+=1
        for j in range(min(len(pool),C["seed_questions"])):
            q,b,z=question(models["coverage"],pool.values(),s+100*w+j,False)
            x=pull("seed_question")
            assert (x["case"],x["action"],x["read"])==(normalize(asdict(q)),b,normalize(asdict(z)))
            y=run(q.root,"seed_trial",installed.script(1,b))
            a,f=actual[q.root]
            v=compare_new(a,f,y,depth,b,q)[0]
            for m in ARMS:
                models[m].add(v)
            assert pull("seed_answer")["fact"]==normalize(asdict(v))
            del pool[q.root]
            st["seed_questions"]+=1
        no_signal=ScopeReader(models["active"].rows)
        remaining={m:dict(pool) for m in ARMS}
        asklog={m:[] for m in ARMS}
        rows={}
        for j in range(min(len(pool),C["questions"])):
            for m in ARMS:
                obj=models[m]
                q,b,pre=question(obj,remaining[m].values(),s+100*w+30+j,m=="active")
                x=pull("question")
                k=q.root,b
                first=k not in rows
                assert (x["arm"],x["case"],x["action"],x["read"],x["first"])==(
                    m,normalize(asdict(q)),b,normalize(asdict(pre)),first)
                assert q.possible()
                a,f=actual[q.root]
                if first:
                    y=run(q.root,"query_"+m,installed.script(1,b))
                    rows[k]=(compare_new(a,f,y,depth,b,q)[0],len(y["trace"]),y)
                v,bill,y=rows[k]
                obj.add(v)
                after=obj.read(q.view("feedback"),b)
                a0=pull("answer")
                assert (a0["fact"],a0["bill"],a0["after"])==(normalize(asdict(v)),bill,normalize(asdict(after)))
                del remaining[m][q.root]
                asklog[m].append(k)
                st[m+"_questions"]+=1
                st[m+"_billed"]+=bill
                st[m+"_disagreed"]+=pre.disagreement
                st[m+"_theories_changed"]+=pre.splits!=after.splits
                st[m+"_sign_changed"]+=(pre.value>0)!=(after.value>0)
                st[m+"_trial_vs_base_"+relation(y["result"],a["result"])]+=1
                st[m+"_trial_vs_old_"+relation(y["result"],f["result"])]+=1
                st[m+"_trial_gained_both"]+=relation(y["result"],a["result"])==relation(y["result"],f["result"])=="gain"
                if m=="active":
                    if pre.disagreement:
                        st["disagreed_sign_changed"]+=(pre.value>0)!=(after.value>0)
                        if (pre.value>0)!=(after.value>0):
                            examples.setdefault("disagreed_sign_changed",dict(seed=s,wave=w,case=q.root,
                                at=q.frame[0],old=f["result"],before=asdict(pre),after=asdict(after),**leaf(y,depth)))
                    else:
                        no_signal.add(v)
        st["coincident_question"]+=len(set(asklog["active"])&set(asklog["coverage"]))
        st["common_root_question"]+=len({r for r,_ in asklog["active"]}&{r for r,_ in asklog["coverage"]})
        old,info,readers=freeze(models,book,C)
        x=pull("freeze")
        assert x["old"]==asdict(old) and x["info"]==info and x["records"]=={m:len(z.rows) for m,z in readers.items()}
        waiting={m:installed.add(Layer(Choice(WAIT),old,readers[m])) for m in MODES}
        learned={m:[] for m in MODES}
        for r in practice:
            a=run(r,"ordinary",installed)
            n=run(r,"entry_first",early)
            c=tested(a,n,depth)
            st["ordinary_both"]+=a["result"]==3
            if depth>len(anchor.layers):
                name=token.rsplit(":",1)[-1]
                st["ordinary_used_"+name]+=1
                d=leaf(a,depth-1)
                st["ordinary_new_"+name]+=d["novel"]
                if d["novel"]:
                    examples.setdefault("ordinary_new_"+name,dict(seed=s,wave=w,token=token,**d))
            bank={}
            for m,p in waiting.items():
                f=bank[m]=run(r,"entry_"+m,p)
                if c:
                    q,b=c
                    assert q.slot==0 and b==q.frame[10] and marks18(f,depth)[0]==(*marks18(n,depth)[0][:4],WAIT,None)
                    learned[m].append(fit_entry(q,f))
                else:
                    assert a["trace"]==f["trace"] and a["result"]==f["result"]
                d=leaf(f,depth)
                st[m+"_fixed_wait_new"]+=d["novel"]
                if d["novel"]:
                    st[m+"_fixed_wait_new_vs_base_"+relation(f["result"],a["result"])]+=1
            for m in ("coverage","nearest"):
                st["fixed_wait_active_vs_"+m+"_"+relation(bank["active"]["result"],bank[m]["result"])]+=1
        plans={"current":installed}
        for m in MODES:
            entry,_=fit(learned[m],"state",C)
            plans[m]=installed.add(Layer(entry,old,readers[m]))
        names={"current":token,**{m:f"{s}:{w}:{m}" for m in MODES}}
        x=pull("drafts")
        assert x["plans"]=={m:p.spec() for m,p in plans.items()} and x["tokens"]==names
        vals={m:[run(r,"panel_"+m,p) for r in panel] for m,p in plans.items()}
        scores={m:tuple(r["result"] for r in v) for m,v in vals.items()}
        costs={m:sum(len(r["trace"]) for r in v) for m,v in vals.items()}
        d=select(scores,costs,(*MODES,"current"))
        x=pull("adopt")
        assert x["decision"]==normalize(d)
        m=d["role"]
        installed,token=plans[m],names[m]
        assert x["chosen"]==token
        st["adopt_"+m]+=1
        if m!="current":
            book={}
            models={k:ScopeReader(()) for k in ARMS}
            examples.setdefault("adopt_"+m,dict(seed=s,wave=w,token=token,steps=costs,
                changes=[dict(old=a["result"],**leaf(b,depth)) for a,b in zip(vals["current"],vals[m],strict=True)
                         if a["result"]!=b["result"]]))
        roles=dict(anchor=anchor,base=plans["current"],installed=installed,**{m:plans[m] for m in MODES})
        bank={m:[run(r,"held_"+m,p) for r in held] for m,p in roles.items()}
        for row in zip(*bank.values(),strict=True):
            runs=dict(zip(bank,row,strict=True))
            st["held"]+=1
            a=runs["active"]
            aa=leaf(a,depth)
            st["held_active_new"]+=aa["novel"]
            q=postread(a,depth,no_signal,old)
            if q:
                st["held_postwait_read"]+=1
                if q[0]!=q[1]:
                    st["held_postwait_read_changed_by_disagreement_facts"]+=1
                    st["held_changed_actual_"+relation(a["result"],runs["base"]["result"])]+=1
                    examples.setdefault("held_interrupt",dict(seed=s,wave=w,base=runs["base"]["result"],model=q,**aa))
            for m,r in runs.items():
                st["held_both_"+m]+=r["result"]==3
                if m!="active":
                    effect0=relation(a["result"],r["result"])
                    st["held_active_vs_"+m+"_"+effect0]+=1
                    st["held_active_vs_"+m+"_trace_change"]+=a["trace"]!=r["trace"]
    assert next(events,None) is None and counts==archive["counts"] and token==archive["final"]
    return dict(seed=s,stages=stages,counts=counts,examples=examples)


def main():
    dest=HERE/"analysis1"
    dest.mkdir()
    x=json.loads((OUT/"exit.json").read_bytes())
    p=json.loads((OUT/"start.json").read_bytes())
    work=jobs()
    assert x["code"]==x["parameter_updates"]==0 and p["seeds"]==[list(j[:2]) for j in work]
    assert all(digest(REPO/k)==v for k,v in p["inputs"].items())
    rows=[]
    counts,total=Counter(),Counter()
    stages=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for r in pool.map(worker,work):
            rows.append(r)
            counts.update(r["counts"])
            for w,s in r["stages"].items():
                total.update(s)
                stages[w].update(s)
    assert counts==x["totals"]
    write(dest/"summary.json",dict(lives=len(rows),pins=len(p["inputs"]),physical=counts,aggregate=total,stages=stages))
    write(dest/"per_life.json",rows)


if __name__=="__main__":
    main()
