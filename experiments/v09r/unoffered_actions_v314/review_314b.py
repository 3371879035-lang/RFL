"""Rebuild the experiment choices, score their actual answers, and audit every real action."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import log
import json

from run_314 import (C,HERE,OUT,REPO,MODES,Drive,Runtime,agenda,comparison,digest,jobs,learn,
                     normalize,recover,rr,read,select,write)
from rfl_unoffered_actions_v314 import Book,category,coverage,experiment,note,positions,updated
from audit_296 import physical,relation


def verify(r,spec,programs,p,q=None):
    physical(r,spec)
    d=Drive((Runtime(p) for p in programs),p,q)
    trace=rr(r).trace
    for t,z in enumerate(trace):
        assert d.act(t,z.at.x,z.at.base,trace[:t])==z.at.action
    assert r["route"]==normalize(d.log) and r["fork"]==d.core.fork


def new_act(row,layer):
    for t,p in enumerate(row["route"]):
        for a,b,k,j in p["pulses"]:
            if a==layer:
                assert k not in p["intents"]
                assert row["trace"][t]["at"]["action"]==k
                return dict(tick=t,prior=b,action=k,axis=j,intents=p["intents"])
    return None


def worker(job):
    i,s,*source=job
    programs,anchor,tag,warm,parent=recover(i,*source)
    installed,token=anchor,tag
    fact={m:[] for m in MODES}
    working=list(warm)
    books={m:Book(warm) for m in MODES}
    trust=.5
    row=read(OUT/"data"/f"{s}.json.gz")
    assert (row["seed"],row["index"],row["initial"],row["source_seed"],row["warm"])==(s,i,tag,parent,len(warm))
    events=iter(row["events"])
    counts=Counter()
    stages={}
    examples={}

    def pull(kind):
        r=next(events)
        assert r["kind"]==kind
        return r

    def frames(r,name,plan,trial=None):
        z=pull("run")
        assert (z["role"],z["case"])==(name,r)
        verify(z,row["worlds"][str(r)],programs,plan,trial)
        n=len(z["trace"])
        counts.update({name:1,"episodes":1,"steps":n})
        st[name+"_steps"]+=n
        return z

    for w,world in enumerate(C["worlds"]):
        cycle=pull("cycle")
        assert (cycle["wave"],cycle["world"],cycle["current"],cycle["trust"])==(w,world,token,trust)
        assert cycle["learnt"]==[len(fact[m]) for m in MODES]
        st=stages[w]=Counter()
        cold=Book(working)
        start_trust=trust
        ordinary={r:frames(r,"ordinary",installed) for r in cycle["practice"]}
        for r,z in ordinary.items():
            st["ordinary_success"]+=z["result"]==3
            if z["result"]!=3:
                st["failed_with_position"]+=bool(tuple(positions(z)))
            if installed.layers:
                layer=len(installed.layers)-1
                e=new_act(z,layer)
                src=token.rsplit(":",1)[-1]
                st["ordinary_used_"+src]+=1
                st["ordinary_changed_"+src]+=e is not None
                if e is not None:
                    examples.setdefault("retained_"+src,dict(seed=s,wave=w,token=token,case=r,result=z["result"],**e))
            if (b:=note(z,s)) is not None:
                assert pull("bound")["fact"]==normalize(asdict(b)) and b.after is None
                for m in MODES:
                    fact[m].append(b)
                st["success_bounds"]+=1
        for j,(opened,p) in enumerate(agenda(ordinary,C["questions"],s+w)):
            e=pull("question")
            random=s+100*w+j
            orig=ordinary[p.root]
            assert orig["result"]!=3 and e["new_reach"]==opened
            pred=experiment(books["hypothesis"],p,trust,C,random)
            ref=experiment(cold,p,start_trust,C,random)["action"]
            b={"hypothesis":pred["action"],"coverage":coverage(books["coverage"],p,random)}
            assert e["prefix"]==normalize(asdict(p)) and normalize(pred)==e["prior"]
            assert (b,ref)==(e["choices"],e["without_updates"])
            same=len(set(b.values()))==1
            st["questions"]+=1
            st["new_reach"]+=opened
            st["before_old_split"]+=orig["fork"] is None or p.tick<=orig["fork"]
            st["old_never_splits"]+=orig["fork"] is None
            st["changed_within_wave"]+=b["hypothesis"]!=ref
            st["chooser_differs"]+=not same
            st["pred_information_positive"]+=pred["information"]>1e-12
            actual={}
            for m,a in b.items():
                if a not in actual:
                    trial=frames(p.root,"trial_shared" if same else "trial_"+m,installed,p.to_query(a))
                    actual[a]=(trial,*comparison(orig,trial,p.to_query(a)))
            answers={}
            judgement={m:actual[b[m]][0]["result"] for m in MODES}
            h,c=judgement["hypothesis"],judgement["coverage"]
            for m,a in b.items():
                trial,x,y=actual[a]
                answers[m]=dict(process=asdict(x),whole=asdict(y))
                r=relation(y.after,y.before)
                st[m+"_trial_"+r]+=1
                st[m+"_trial_spent"]+=len(trial["trace"])
                st[m+"_unreachable_gain"]+=opened and r=="gain"
                st[m+"_nointent_gain"]+=orig["fork"] is None and r=="gain"
                st[m+"_immediate_save"]+=bool(p.missing & x.left[2] & ~x.right[2])
                fact[m].append(y)
                books[m].add(x)
                if m=="hypothesis":
                    z=category(x.left,x.right)
                    g,l=pred["global_p"][z],pred["local_p"][z]
                    st["nll_global"]-=log(g)
                    st["nll_local"]-=log(l)
                    st["nll_mixture"]-=log((1-pred["weight"])*g+pred["weight"]*l)
                    oldtrust=trust
                    trust=updated(pred,z)
                    st["trust_changed_from_reply"]+=trust!=pred["weight"]
                    working.append(x)
                    if opened and r=="gain":
                        examples.setdefault("new_reach_gain",dict(seed=s,wave=w,no_split=orig["fork"] is None,
                            case=p.root,tick=p.tick,prior=p.acting,intents=orig["route"][p.tick]["intents"],
                            action=a,old=orig["result"],new=trial["result"],p_before=[g,l],trust=[oldtrust,trust],
                            response=[x.left,x.right],information=pred["information"]))
                    if not same and b[m]!=ref:
                        examples.setdefault("updated_experiment",dict(seed=s,wave=w,case=p.root,tick=p.tick,
                            without_updates=ref,actual=a,coverage=b["coverage"],old=orig["result"],new=h,other=c,
                            response=[x.left,x.right],trust=[oldtrust,trust]))
            a=pull("answer")
            assert normalize(answers)==a["answers"] and trust==a["trust"]
            st["hypothesis_vs_coverage_trial_"+relation(h,c)]+=1
        drafts={m:installed.extend(learn(fact[m],"state")) for m in MODES}
        plans={"current":installed,**drafts}
        names={"current":token,**{m:f"{s}:{w}:{m}" for m in MODES}}
        res=pull("drafts")
        assert res["plans"]=={m:p.spec() for m,p in plans.items()} and res["tokens"]==names
        pp={m:[frames(r,"panel_"+m,p) for r in cycle["panel"]] for m,p in plans.items()}
        vals={m:tuple(z["result"] for z in a) for m,a in pp.items()}
        paid={m:sum(len(z["trace"]) for z in a) for m,a in pp.items()}
        e=pull("adopt")
        assert e["decision"]==normalize(select(vals,paid,(*MODES,"current")))
        m=e["decision"]["role"]
        token,installed=names[m],plans[m]
        assert token==e["chosen"]
        st["adopt_"+m]+=1
        if m!="current":
            fact={m:[] for m in MODES}
            pairs=zip(pp[m],pp["current"],strict=True)
            examples.setdefault("adopt_"+m,dict(seed=s,wave=w,token=token,steps=paid,
                changing=[dict(case=z["case"],old=b["result"],new=z["result"],pulse=new_act(z,len(installed.layers)-1))
                          for z,b in pairs if z["result"]!=b["result"]]))
        held={m:[frames(r,"held_"+m,p) for r in cycle["held"]]
              for m,p in dict(anchor=anchor,base=plans["current"],installed=installed,**drafts).items()}
        st["roots"]+=len(cycle["held"])
        for v in zip(*held.values(),strict=True):
            group=dict(zip(held,v,strict=True))
            hyp=group["hypothesis"]
            for m,r in group.items():
                st["held_both_"+m]+=r["result"]==3
                if m!="hypothesis":
                    st["held_hypothesis_vs_"+m+"_"+relation(hyp["result"],r["result"])]+=1
            for m in MODES:
                r=group[m]
                st["held_novel_"+m]+=new_act(r,len(drafts[m].layers)-1) is not None
            if hyp["trace"]!=group["coverage"]["trace"]:
                st["held_choices_differ"]+=1
        st["final_trust"]=trust
    assert next(events,None) is None and row["final"]==token and row["counts"]==counts
    return dict(seed=s,stages=stages,counts=counts,examples=examples)


def main():
    output=HERE/"analysis2"
    output.mkdir()
    m=json.loads((OUT/"start.json").read_bytes())
    ack=json.loads((OUT/"exit.json").read_bytes())
    work=jobs()
    assert ack["code"]==ack["parameter_updates"]==0 and m["seeds"]==[list(j[:2]) for j in work]
    assert all(digest(REPO/k)==v for k,v in m["inputs"].items())
    all_rows=[]
    counts=Counter()
    stages=defaultdict(Counter)
    total=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for r in pool.map(worker,work):
            all_rows.append(r)
            counts.update(r["counts"])
            for w,st in r["stages"].items():
                stages[w].update(st)
                total.update(st)
    assert counts==ack["totals"]
    write(output/"summary.json",dict(aggregate=total,stages=stages,lives=len(all_rows),inputs=len(m["inputs"]),physical=counts))
    write(output/"per_life.json",all_rows)


if __name__=="__main__":
    main()
