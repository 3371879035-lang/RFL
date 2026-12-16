"""Read-only verification of the frozen continuation, physical trials and actual entry differences."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import json

from run_317 import (C,HERE,OUT,REPO,Drive,Layer,Choice,Runtime,ACT,WAIT,METHODS,
                     add,ask,candidates,digest,extract,fit,jobs,marks,normalize,
                     observed_entry,read,recover,rr,select,write)
from audit_296 import physical,relation


def replay(row,spec,p,proposals,plan):
    physical(row,spec)
    d=Drive((Runtime(x) for x in p),plan,proposals)
    trace=rr(row).trace
    for t,x in enumerate(trace):
        assert d.act(t,x.at.x,x.at.base,trace[:t])==x.at.action
    assert normalize(d.log)==row["route"] and d.base.base.core.fork==row["fork"]


def branch(row,depth):
    return dict(root=row["case"],outcomes=row["result"],choices=marks(row,depth),acts=marks(row,depth,"edits"))


def worker(job):
    i,s,*q=job
    ps,anchor,tag,proposals,book,source=recover(i,*q)
    b=read(OUT/"data"/f"{s}.json.gz")
    assert (b["seed"],b["index"],b["source_seed"],b["initial"])==(s,i,source,tag)
    ev=iter(b["events"])
    installed,token=anchor,tag
    counts,examples=Counter(),{}
    stages={}

    def pull(kind):
        e=next(ev)
        assert e["kind"]==kind
        return e

    def tape(r,role,plan):
        o=pull("run")
        assert (o["case"],o["role"])==(r,role)
        replay(o,b["worlds"][str(r)],ps,proposals,plan)
        n=len(o["trace"])
        counts.update({"episodes":1,"steps":n,role:1})
        st[role+"_steps"]+=n
        return o

    for w,world in enumerate(C["worlds"]):
        st=stages[w]=Counter()
        e=pull("cycle")
        assert (e["current"],e["wave"],e["world"],e["prior"])==(token,w,world,len(book))
        dev,practice,panel,held=(e[k] for k in ("dev","practice","panel","held"))
        roots=[r for bank in (dev,practice,panel,held) for r in bank]
        assert len(set(roots))==len(roots)
        assert all(r not in roots for r,_ in book)
        assert tuple(map(len,(dev,practice,panel,held)))==tuple(3*C[k] for k in
                   ("development_each","practice_each","panel_each","held_each"))
        depth=len(installed.layers)
        first,force=installed.script(0),installed.script(1)
        normal,pool={},{}
        for r in dev:
            a=normal[r]=tape(r,"dev_base",installed)
            f=tape(r,"dev_force",force)
            if (p:=extract(a,f,depth,1)) is not None:
                book[p.key]=p
                if p.possible():
                    pool[p.key]=p
        for k in range(C["deep_questions"]):
            z=ask(book.values(),pool.values(),C,s+100*w+k)
            if z is None:
                break
            p,v=z
            q=pull("question")
            assert q["case"]==normalize(asdict(p)) and q["choices"]==list(v) and p.possible()
            y=tape(p.root,"dev_delay",installed.script(p.slot+1))
            book[p.key]=replace(p,results=(*p.results[:2],y["result"]))
            n=extract(normal[p.root],y,depth,p.slot+1)
            del pool[p.key]
            if n:
                assert n.key not in book and n.frame[0]>p.frame[0]
                book[n.key]=n
                if n.possible():
                    pool[n.key]=n
            q=pull("answer")
            assert q["case"]==normalize(asdict(book[p.key]))
            assert q["reached"]==(normalize(asdict(n)) if n else None)
            st["dev_questions"]+=1
            st["dev_later_acted"]+=n is not None
            st["dev_disagreement"]+=v[0]!=v[1]
        late,info=fit(book.values(),"feedback",C)
        q=pull("freeze")
        assert q["late"]==asdict(late) and q["info"]==info
        st["late_conditions"]+=late.axis is not None
        st["late_uses_process"]+=late.axis is not None and late.axis>=11
        learned=installed.add(Layer("feedback",Choice(WAIT),late))
        records=[]
        for r in practice:
            a=tape(r,"ordinary",installed)
            n=tape(r,"entry_act",first)
            f=tape(r,"entry_force",force)
            h=tape(r,"entry_own",learned)
            st["ordinary_both"]+=a["result"]==3
            if depth>len(anchor.layers):
                name=token.rsplit(":",1)[-1]
                e1=marks(a,depth-1)
                acted=marks(a,depth-1,"edits")
                st["ordinary_use_"+name]+=1
                st["ordinary_acted_"+name]+=bool(acted)
                st["ordinary_wait_"+name]+=bool(e1 and e1[0][-1]==WAIT)
                st["ordinary_acted_after_wait_"+name]+=bool(acted and acted[0][1]>=1)
                if acted and acted[0][1]>=1:
                    examples.setdefault("ordinary_wait_"+name,dict(seed=s,wave=w,token=token,**branch(a,depth-1)))
            p,more=observed_entry(a,n,f,h,depth)
            if p:
                records.append(p)
                for x in more:
                    add(book,x)
                st["measured_entry"]+=1
                fx,ox=marks(f,depth,"edits"),marks(h,depth,"edits")
                st["measured_force_acts"]+=bool(fx)
                st["measured_own_acts"]+=bool(ox)
                st["measured_own_after_multiple"]+=bool(ox and ox[0][1]>=2)
                st["measured_wait_change_trace"]+=h["trace"]!=f["trace"]
                text=relation(h["result"],f["result"])
                st["measured_own_vs_force_"+text]+=1
                if ox and text=="gain":
                    st["measured_better_with_own_act"]+=1
                    examples.setdefault("actual_better_wait",dict(seed=s,wave=w,old=a["result"],first=n["result"],
                                                        force=branch(f,depth),learned=branch(h,depth)))
        drafts,info=candidates(installed,records,late,C)
        plans={"current":installed,**drafts}
        names={"current":token,**{m:f"{s}:{w}:{m}" for m in METHODS}}
        q=pull("drafts")
        assert q["plans"]=={m:x.spec() for m,x in plans.items()} and q["tokens"]==names and q["info"]==info
        a,b0,c=(drafts[m].layers[-1] for m in METHODS)
        assert b0.late is c.late and a.entry==b0.entry
        st["entry_models_differ"]+=b0.entry!=c.entry
        op={m:[tape(r,"panel_"+m,p) for r in panel] for m,p in plans.items()}
        vals={m:tuple(r["result"] for r in v) for m,v in op.items()}
        steps={m:sum(len(r["trace"]) for r in v) for m,v in op.items()}
        decision=select(vals,steps,(*METHODS,"current"))
        q=pull("adopt")
        assert q["decision"]==normalize(decision)
        m=decision["role"]
        installed,token=plans[m],names[m]
        assert token==q["chosen"]
        st["adopt_"+m]+=1
        if m!="current":
            book={}
            examples.setdefault("adopt_"+m,dict(seed=s,wave=w,token=token,cost=steps,read=asdict(installed.layers[-1]),
                 change=[dict(old=o["result"],**branch(p,depth)) for o,p in zip(op["current"],op[m],strict=True)
                         if o["result"]!=p["result"]]))
        results={m:[tape(r,"held_"+m,p) for r in held] for m,p in
                 dict(anchor=anchor,base=plans["current"],installed=installed,**drafts).items()}
        for rs in zip(*results.values(),strict=True):
            bank=dict(zip(results,rs,strict=True))
            d,ref=bank["direct"],bank["proxy"]
            md,mr=marks(d,depth),marks(ref,depth)
            st["held"]+=1
            for m,r in bank.items():
                st["held_both_"+m]+=r["result"]==3
                if m!="direct":
                    v=relation(d["result"],r["result"])
                    st["held_direct_vs_"+m+"_"+v]+=1
                if m in METHODS:
                    q=marks(r,depth)
                    if q:
                        st[f"held_{m}_entry_{q[0][-1]}"]+=1
            assert bool(md)==bool(mr)
            if md:
                t=md[0][0]
                assert md[0][:-1]==mr[0][:-1] and d["trace"][:t]==ref["trace"][:t]
                st["held_first_reached"]+=1
                if md[0][-1]!=mr[0][-1]:
                    st["entry_changed"]+=1
                    st[f"transition_{mr[0][-1]}_to_{md[0][-1]}"]+=1
                    a=marks(d,depth,"edits")
                    v=relation(d["result"],ref["result"])
                    if md[0][-1]==WAIT and a:
                        st["new_wait_actually_acted"]+=1
                        st["new_wait_acted_"+v]+=1
                    if v!="same":
                        examples.setdefault("measured_entry_"+v,dict(seed=s,wave=w,proxy=branch(ref,depth),
                                                                  direct=branch(d,depth),common_late=asdict(late)))
            st["primary_trace_change"]+=d["trace"]!=ref["trace"]
    assert next(ev,None) is None and counts==b["counts"] and b["final"]==token
    return dict(seed=s,stages=stages,counts=counts,examples=examples)


def main():
    dest=HERE/"analysis1"
    dest.mkdir()
    x=json.loads((OUT/"exit.json").read_bytes())
    z=json.loads((OUT/"start.json").read_bytes())
    work=jobs()
    assert x["code"]==x["parameter_updates"]==0 and z["seeds"]==[list(j[:2]) for j in work]
    assert all(digest(REPO/k)==v for k,v in z["inputs"].items())
    people=[]
    totals,all_counts=Counter(),Counter()
    stages=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for row in pool.map(worker,work):
            people.append(row)
            totals.update(row["counts"])
            for w,o in row["stages"].items():
                stages[w].update(o)
                all_counts.update(o)
    assert totals==x["totals"]
    write(dest/"summary.json",dict(lives=len(people),pins=len(z["inputs"]),physical=totals,
                                  aggregate=all_counts,stages=stages))
    write(dest/"per_life.json",people)


if __name__=="__main__":
    main()
