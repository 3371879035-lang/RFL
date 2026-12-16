"""Reconcile path hypotheses with both physical trajectories and the deployed decisions."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import log
import gzip
import json

from run_301 import HERE,REPO,book_excluding,digest,donor_book,inputs,receipt,study,write
from audit_296 import Tape,encode,physical,relation
from rfl_path_feedback import VIEWS


def contrast(r,old,alt,moves):
    f=r.fact
    k=f.context.key
    t=k.t
    b,a=old["trace"],alt["trace"]
    assert moves==((t,k.was,k.try_),)
    assert a[:t]==b[:t] and tuple(a[t]["at"]["x"])==f.context.x
    assert (f.nominal,f.actual)==(old["result"],alt["result"])
    delta=lambda a,b: (a>b)-(a<b)
    first=tuple(delta(a[t][v],b[t][v]) for v in ("made","heat"))
    if min(len(b),len(a))>t+2:
        j=t+3
        total=lambda z:sum(q["made"] for q in z[t:j])
        late=(delta(total(a),total(b)),delta(a[j-1]["heat"],b[j-1]["heat"]))
    else:
        late=(None,None)
    assert r.path.immediate==first and r.path.later==late
    return first,late


def pattern(g,first,late,old,y):
    tag=relation(y,old)
    g["pair_"+tag]+=1
    g["first_change_"+tag]+=any(first)
    g["missing_later_"+tag]+=late[0] is None
    g["later_public_zero_after_difference_"+tag]+=any(first) and late==(0,0)
    g["later_nonzero_"+tag]+=late[0] is not None and any(late)


def inspect(job):
    seed,i,source,prior,c,history,donors=job
    with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
        z=json.load(f)
    assert (z["seed"],z["index"],z["old_seed"])==(seed,i,prior["old_seed"])
    tape=Tape(z)
    replay=study(tape,seed,i,source,prior,c,history,donors)
    assert encode(replay)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.todo and all(not v for v in tape.by_case.values())
    raw,trial,ask={}, {}, {}
    arms={a:Counter() for a in c["arms"]}
    slots={a:Counter() for a in ("common","active")}
    logs={a:Counter() for a in slots}
    paid=Counter()
    shared=Counter()
    held=defaultdict(dict)
    selections=defaultdict(dict)
    fresh_questions=[]
    for e in z["events"]:
        k=e["kind"]
        x,a=e.get("case"),e.get("arm","shared")
        if k=="run":
            physical(e,z["worlds"][str(x)])
            role=e["role"]
            if role.startswith("held"):
                held[x][a,role]=e
            else:
                charged=arms.values() if a=="shared" else (
                    (arms[a],) if a in arms else (arms[v] for v in arms if v!="active"))
                for g in charged:
                    g["learning_steps"]+=len(e["trace"])
                    if role.startswith("ordinary"):
                        for b in c["step_landmarks"]:
                            g[f"both_within_{b}"]+=e["result"]==3 and g["learning_steps"]<=b
            if role in ("ordinary_review","ordinary_reserve"):
                raw[x]=e
            elif role in ("inherited_review","paired_question"):
                trial[a,x]=e
            elif role=="ordinary_after":
                arms[a]["after_actual_edit"]+=bool(tape.moves[id(e)])
        elif k=="review_receipt":
            r=receipt(e["receipt"])
            v=trial["shared",x]
            u=raw[x]
            first,late=contrast(r,u,v,tape.moves[id(v)])
            pattern(shared,first,late,r.fact.nominal,r.fact.actual)
        elif k=="budget":
            budget=e
            shared["extra_slots"]+=e["count"]
            assert not set(e["review"])&set(e["reserve"])
            assert set(raw)==set(e["review"])|set(e["reserve"])
        elif k=="question":
            assert e["slot"]==paid[a] and x in budget["roots"] and (a,x) not in ask
            assert e["nominal"]==raw[x]["result"] and x in e["read"]["frames"][e["family"]]
            g=slots[a]
            q=e["read"]
            g["questions"]+=1
            g["path_selected"]+=q["targeted"]
            g["changed_from_same_fact_terminal"]+=(x,e["context"])!=(q["terminal_case"],q["terminal_context"])
            if q["targeted"]:
                p=q["path"]
                assert a=="active" and p["priority"]>0 and min(p["values"])<=0<max(p["values"])
                g["selected_"+p["view"]]+=1
            ask[a,x]=e
        elif k=="received":
            q=ask.pop((a,x))
            r=receipt(e["receipt"])
            v=trial[a,x]
            before=raw[x]
            first,late=contrast(r,before,v,tape.moves[id(v)])
            fact=r.fact
            g=slots[a]
            pattern(g,first,late,fact.nominal,fact.actual)
            g["use_reversed"]+=((e["before"] or 0)>0)!=((e["after"] or 0)>0)
            p=q["read"]["path"]
            if p:
                g["predicted_questions"]+=1
                g["questions_with_path_prior_information"]+=p["detail"] is not None and p["detail"]["information"]>0
                for n,vv in p["predictions"].items():
                    assert all(v>0 for v in vv) and abs(sum(vv)-1)<1e-12
                    ll=log(vv[fact.actual])
                    logs[a][n]+=ll
                    g["loss_"+n]-=ll
                    g["brier_"+n]+=sum((t-(j==fact.actual))**2 for j,t in enumerate(vv))
                if q["read"]["targeted"]:
                    observed=Counter()
                    pattern(observed,first,late,fact.nominal,fact.actual)
                    g.update({f"targeted_{k}":v for k,v in observed.items()})
                    if len(fresh_questions)<8:
                        fresh_questions.append(dict(question=q,answer=e))
            assert dict(logs[a])==e["predictive_loglik"]
            paid[a]+=1
        elif k=="selection":
            phase=e["phase"]
            p=e["choice"]
            arms[a][phase+"_"+p["role"]]+=1
            selections[a][phase]=p
            cur=p["profiles"]["current"]
            valid={k for k,d in p["profiles"].items() if d!=cur and all(x&y==y for x,y in zip(d,cur))}
            assert valid==set(p["admissible"])
    assert not ask and all(paid[a]==budget["count"] for a in slots)
    assert set(held).isdisjoint(raw)
    examples={}
    for a,g in arms.items():
        g["retained_new"]=selections[a]["whole"]["role"]=="derived" and selections[a]["recheck"]["role"]=="current"
    for x,items in held.items():
        basis=items["shared","held_basis"]
        base_y=basis["result"]
        shared["held_basis_both"]+=base_y==3
        shared["held_inherited_both"]+=items["shared","held_inherited"]["result"]==3
        for a,g in arms.items():
            p=items[a,"held_proposal"]
            d=items[a,"held_live"]
            u=tape.moves[id(p)]
            g["draft_both"]+=p["result"]==3
            g["draft_edit"]+=bool(u)
            g["draft_vs_basis_"+relation(p["result"],base_y)]+=1
            g["live_both"]+=d["result"]==3
            for other in ("terminal","initial","flow"):
                opponent=items[other,"held_proposal"]
                add=tape.moves[id(opponent)]
                if u!=add:
                    i=min(k[0] for k in (*u,*add))
                    assert p["trace"][:i]==opponent["trace"][:i]==basis["trace"][:i]
                    out=relation(p["result"],opponent["result"])
                    g["draft_vs_"+other+"_different_edit"]+=1
                    g["draft_vs_"+other+"_changed_"+out]+=1
                    if g["retained_new"] and out!="same":
                        site=a,other,out
                        examples.setdefault(site,dict(a=a,other=other,out=out,case=x,base=base_y,
                                                       draft=p["result"],opponent=opponent["result"],
                                                       edit=u,other_edit=add))
                g["live_vs_"+other+"_"+relation(d["result"],items[other,"held_live"]["result"])]+=1
            if g["retained_new"]:
                assert p["trace"]==d["trace"]
                g["settled_actual_edit"]+=bool(u)
    return dict(seed=seed,index=z["index"],source=z["source"],common=shared,questions=slots,arms=arms,
                examples=list(examples.values()),targeted=fresh_questions,totals=z["totals"])


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=start["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/k)==h for k,h in start["inputs"].items())
    sources,rows,bg,_,_=inputs(c)
    assert encode(sources)==start["sources"] and encode(rows)==start["prior"] and bg==start["background"]
    assert sum(len(r["path"]) for r in rows)==start["donor_pairs"]
    anc={a:(book_excluding(bg,a),donor_book(rows,a)) for a in {row["ancestor"] for row in rows}}
    jobs=[(c["seed_start"]+i,i,sources[r["source"]],r,c,*anc[r["ancestor"]]) for i,r in enumerate(rows)]
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{j[0]}.json.gz" for j in jobs}
    all_total,shared=Counter(),Counter()
    arms,questions=defaultdict(Counter),defaultdict(Counter)
    per=[]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for r in pool.map(inspect,jobs):
            all_total.update(r.pop("totals"))
            shared.update(r["common"])
            for a,v in r["arms"].items():
                arms[a].update(v)
            for a,v in r["questions"].items():
                questions[a].update(v)
            per.append(r)
            if len(per)%30==0:
                print(len(per),"lives checked",flush=True)
    assert all_total==end["totals"]
    brief=dict(lives=len(per),shared=shared,arms=arms,questions=questions,totals=all_total)
    write(out/"summary.json",brief)
    write(out/"per_life.json",per)
    print(json.dumps(brief,indent=2))


if __name__=="__main__":
    main()
