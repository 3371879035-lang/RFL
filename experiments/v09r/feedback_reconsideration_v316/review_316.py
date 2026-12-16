"""Audit complete physical continuations, learned reads, and subsequent ordinary use."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import json

from run_316 import (C,HERE,OUT,REPO,Drive,Runtime,KEEP,ACT,WAIT,METHODS,ask,marks,extract,drafts_for,
                     digest,jobs,normalize,read,rr,recover,select,write)
from audit_296 import physical,relation


def verify(z,spec,programs,plan,proposals):
    physical(z,spec)
    p=Drive((Runtime(v) for v in programs),plan,proposals)
    rr0=rr(z).trace
    for t,r in enumerate(rr0):
        assert p.act(t,r.at.x,r.at.base,rr0[:t])==r.at.action
    assert normalize(p.log)==z["route"] and p.base.base.core.fork==z["fork"]


def leaf(z,i):
    return dict(case=z["case"],result=z["result"],decisions=marks(z,i),moves=marks(z,i,"edits"))


def worker(job):
    i,s,*args=job
    ps,anchor,tag,proposals,entry,late,parent=recover(i,*args)
    z=read(OUT/"data"/f"{s}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,s,tag,parent)
    installed,token=anchor,tag
    stages={}
    counts,examples=Counter(),{}
    es=iter(z["events"])

    def pull(kind):
        e=next(es)
        assert e["kind"]==kind
        return e

    def trial(r,role,plan):
        e=pull("run")
        assert (e["case"],e["role"])==(r,role)
        verify(e,z["worlds"][str(r)],ps,plan,proposals)
        n=len(e["trace"])
        counts.update({role:1,"steps":n,"episodes":1})
        st[role+"_steps"]+=n
        return e

    for w,world in enumerate(C["worlds"]):
        st=stages[w]=Counter()
        e=pull("cycle")
        assert (e["wave"],e["world"],e["current"],e["entry"],e["late"])==(w,world,token,len(entry),len(late))
        st["entry_before_wave"]=len(entry)
        st["late_before_wave"]=len(late)
        terms=e["practice"],e["panel"],e["held"]
        assert tuple(map(len,terms))==tuple(3*C[k] for k in ("ordinary_each","panel_each","held_each"))
        depth=len(installed.layers)
        p0,p1=installed.script(0),installed.script(1)
        ordinary,pool={},{}
        for r in e["practice"]:
            a=ordinary[r]=trial(r,"ordinary",installed)
            b=trial(r,"scheduled_first",p0)
            h=trial(r,"scheduled_next",p1)
            st["ordinary_both"]+=a["result"]==3
            if depth:
                name=installed.layers[-1].method
                q=marks(a,depth-1)
                m=marks(a,depth-1,"edits")
                st["ordinary_use_"+name]+=1
                st["ordinary_act_"+name]+=bool(m)
                st["ordinary_decline_late_"+name]+=len(q)>1 and q[-1][-1]==KEEP
                st["ordinary_wait_again_"+name]+=len(q)>1 and q[1][-1]==WAIT
                st["ordinary_act_after_multiple_wait_"+name]+=bool(m and m[0][1]>=2)
                if m:
                    examples.setdefault("ordinary_acted_"+name,dict(seed=s,wave=w,token=token,**leaf(a,depth-1)))
                    if m[0][1]>=2:
                        examples.setdefault("ordinary_multi_"+name,dict(seed=s,wave=w,token=token,**leaf(a,depth-1)))
            first=extract(a,b,depth,0)
            late0=extract(a,h,depth,1)
            if first:
                entry[r]=replace(first,results=(*first.results[:2],h["result"]))
                st["first_reached"]+=1
            if late0:
                assert first is not None
                late[late0.key]=late0
                if late0.possible():
                    pool[late0.key]=late0
                st["second_reached"]+=1
                st["force_next_vs_keep_"+relation(h["result"],a["result"])]+=1
        for k in range(C["questions"]):
            pick=ask(late.values(),pool.values(),C,s+100*w+k)
            if pick is None:
                break
            q,v=pick
            ev=pull("question")
            assert ev["case"]==normalize(asdict(q)) and ev["choices"]==list(v) and q.possible()
            h=trial(q.root,"extra_wait",installed.script(q.slot+1))
            p=extract(ordinary[q.root],h,depth,q.slot+1)
            f=late[q.key]=replace(q,results=(*q.results[:2],h["result"]))
            del pool[q.key]
            if p:
                assert p.key not in late and p.frame[0]>q.frame[0]
                late[p.key]=p
                if p.possible():
                    pool[p.key]=p
            a=pull("answer")
            assert a["case"]==normalize(asdict(f)) and a["reached"]==(normalize(asdict(p)) if p else None)
            rv=relation(h["result"],q.results[1])
            st["questions"]+=1
            st["question_disagrees"]+=v[0]!=v[1]
            st["question_on_slot_3_or_later"]+=q.slot>=2
            st["question_base_success_other_failed"]+=q.results[0]==3
            st["another_wait_acted"]+=p is not None
            st["another_wait_vs_act_"+rv]+=1
            st["another_wait_vs_keep_"+relation(h["result"],q.results[0])]+=1
            if p:
                st["actual_later_action_vs_act_"+rv]+=1
                if rv=="gain" and relation(h["result"],q.results[0])=="gain":
                    examples.setdefault("actual_wait_beats_both",dict(seed=s,wave=w,
                        compared=asdict(q),later=leaf(h,depth)))
        drafts,info=drafts_for(installed,entry.values(),late.values(),C)
        plans={"current":installed,**drafts}
        names={"current":token,**{m:f"{s}:{w}:{m}" for m in METHODS}}
        d=pull("drafts")
        assert d["plans"]=={m:p.spec() for m,p in plans.items()} and d["info"]==info and d["tokens"]==names
        p=drafts["feedback"].layers[-1].late
        uses=p.axis is not None and p.axis>=11
        st["feedback_condition"]+=uses
        st["recheck_read_differs"]+=p!=drafts["state"].layers[-1].late
        st["late_fit_roots"]=info["feedback"]["roots"]
        st["late_fit_records"]=info["feedback"]["records"]
        panel={m:[trial(r,"panel_"+m,p0) for r in e["panel"]] for m,p0 in plans.items()}
        result={m:tuple(q["result"] for q in bank) for m,bank in panel.items()}
        steps={m:sum(len(q["trace"]) for q in bank) for m,bank in panel.items()}
        verdict=select(result,steps,(*METHODS,"current"))
        a=pull("adopt")
        assert a["decision"]==normalize(verdict)
        k=verdict["role"]
        st["adopt_"+k]+=1
        installed,token=plans[k],names[k]
        assert token==a["chosen"]
        if k!="current":
            entry,late={},{}
            examples.setdefault("adoption_"+k,dict(seed=s,wave=w,token=token,steps=steps,
                read=asdict(installed.layers[-1]),
                changes=[dict(old=x["result"],**leaf(y,depth)) for x,y in zip(panel["current"],panel[k],strict=True)
                         if x["result"]!=y["result"]]))
        held={m:[trial(r,"held_"+m,p0) for r in e["held"]] for m,p0 in
              dict(anchor=anchor,base=plans["current"],installed=installed,**drafts).items()}
        for rows in zip(*held.values(),strict=True):
            q=dict(zip(held,rows,strict=True))
            st["held_roots"]+=1
            for m,b in q.items():
                st["held_both_"+m]+=b["result"]==3
                if m!="feedback":
                    st["held_fb_vs_"+m+"_"+relation(q["feedback"]["result"],b["result"])]+=1
                    st["held_fb_vs_"+m+"_trace_change"]+=q["feedback"]["trace"]!=b["trace"]
                if m in METHODS:
                    d=marks(b,depth)
                    mv=marks(b,depth,"edits")
                    st["held_recheck_"+m]+=len(d)>1
                    st["held_recheck_decline_"+m]+=bool(len(d)>1 and d[-1][-1]==KEEP)
                    st["held_recheck_wait_again_"+m]+=bool(len(d)>1 and d[1][-1]==WAIT)
                    st["held_act_multiple_wait_"+m]+=bool(mv and mv[0][1]>=2)
                    if m=="feedback" and len(d)>1 and uses:
                        st["held_feedback_field_read"]+=1
            ref,fb=q["forced"],q["feedback"]
            d0,d1=marks(ref,depth),marks(fb,depth)
            if len(d0)>1 and len(d1)>1:
                assert d0[1][:4]==d1[1][:4]
                t=d1[1][0]
                assert ref["trace"][:t]==fb["trace"][:t]
                if d1[1][-1]!=ACT:
                    r=relation(fb["result"],ref["result"])
                    st["held_reversal_"+r]+=1
                    if r!="same":
                        examples.setdefault("held_reversal_"+r,dict(seed=s,wave=w,forced=leaf(ref,depth),
                                                                    recheck=leaf(fb,depth),read=asdict(p)))
    assert next(es,None) is None and counts==z["counts"] and z["final"]==token
    return dict(seed=s,stages=stages,counts=counts,examples=examples)


def main():
    to=HERE/"analysis1"
    to.mkdir()
    x=json.loads((OUT/"exit.json").read_bytes())
    p=json.loads((OUT/"start.json").read_bytes())
    work=jobs()
    assert x["code"]==x["parameter_updates"]==0 and p["seeds"]==[list(j[:2]) for j in work]
    assert all(digest(REPO/k)==v for k,v in p["inputs"].items())
    all_rows=[]
    counts,total=Counter(),Counter()
    stages=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for r in pool.map(worker,work):
            all_rows.append(r)
            counts.update(r["counts"])
            for w,st in r["stages"].items():
                stages[w].update(st)
                total.update(st)
    assert counts==x["totals"]
    write(to/"summary.json",dict(lives=len(all_rows),physical=counts,inputs=len(p["inputs"]),
                               stages=stages,aggregate=total))
    write(to/"per_life.json",all_rows)


if __name__=="__main__":
    main()
