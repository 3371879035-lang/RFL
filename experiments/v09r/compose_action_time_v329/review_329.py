
"""Read actual facts, independently check dynamics, and separate learning effects from trial wins."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_329 import (C, HERE, MODES, OUT, REPO, Drive, actual, digest, jobs, normalize,
                     read, receipt, repairs, restore, rr, study, write)
from review_327 import Tape, physical, relation, when_changed

AN=HERE/"analysis1"
REL=("gain","loss","trade","same")


class Replay(Tape):
    def __init__(self,z):
        super().__init__(z)
        self.ground={**z["archived_worlds"],**self.specs}

    def run(self,_,events,r,ps,plan,p,role):
        row=self.order.popleft()
        assert (row["case"],row["role"])==(r,role)
        physical(row,self.ground[str(r)])
        d=Drive(r,ps,plan,p)
        truth=rr(row).trace
        for j,s in enumerate(truth):
            assert d.act(j,s.at.x,s.at.base,truth[:j])==s.at.action
        assert normalize(d.route)==row["route"] and d.fork==row["fork"]
        events.append(row)
        return row


def record(c,examples,n):
    s=n["source"]
    f=n["family"]
    i=f["taken"]
    a,t,j,x=map(receipt,(f["action"],f["time"],f["joined"],n["single"]))
    take=receipt(i)
    assert not repairs(a,take) and not repairs(t,take)
    assert a.q.frame==take.q.frame and t.q.key==take.q.key
    assert j.q.action==a.q.action and j.q.frame==t.q.frame and j.q!=x.q
    assert (x.q.frame==take.q.frame) != (x.q.key==take.q.key)
    assert {w.native for w in (take,a,t,j,x)}=={take.native}
    assert n["interaction"]==j.direction-a.direction-t.direction+take.direction
    c[s+"_bought"]+=1
    c[s+"_joint_steps"]+=j.steps[1]
    c[s+"_single_steps"]+=x.steps[1]
    c[s+"_interaction_pos"]+=n["interaction"]>0
    c[s+"_interaction_neg"]+=n["interaction"]<0
    c[s+"_interaction_zero"]+=n["interaction"]==0
    c[s+"_joint_strictly_beats_three_partials"]+=all(
        relation(j.changed,z.changed)=="gain" for z in (take,a,t))
    for k,z in (("joint",j),("single",x)):
        ans=repairs(z,take)
        c[f"{s}_{k}_repairs"]+=ans
        c[f"{s}_{k}_against_incumbent_{relation(z.changed,z.native)}"]+=1
        c[f"{s}_{k}_against_own_{relation(z.changed,take.changed)}"]+=1
    r=relation(j.changed,x.changed)
    c[s+"_joint_vs_extra_"+r]+=1
    c[s+"_joint_only_repairs"]+=repairs(j,take) and not repairs(x,take)
    c[s+"_single_only_repairs"]+=repairs(x,take) and not repairs(j,take)
    if repairs(j,take) and not repairs(x,take):
        examples.setdefault(s+"_joint_only_repairs",n)
    if repairs(x,take) and not repairs(j,take):
        examples.setdefault(s+"_single_only_repairs",n)
    if n["interaction"]<0:
        examples.setdefault(s+"_deleterious_combination",n)


def score(c,pool,s,w,d,chosen,ex):
    current=pool["current"]
    link=pool["linked"]
    kept=pool.get("installed",pool[chosen])
    assert kept["trace"]==pool[chosen]["trace"] and kept["result"]==pool[chosen]["result"]
    n=actual(link,d)
    for m,b in pool.items():
        k=f"{s}_{m}"
        res=b["result"]
        c[k+"_both"]+=res==3
        c[k+"_deadline"]+=bool(res&1)
        c[k+"_integrity"]+=bool(res&2)
        c[k+"_steps"]+=len(b["trace"])
        c[k+"_against_current_"+relation(res,current["result"])]+=1
        t=actual(b,d)
        if t:
            c[k+"_actions"]+=1
            c[k+"_late_actions"]+=t["at"]>t["origin"]
            c[k+"_with_extra_support"]+=t["belief"]["extra_roots"]>0
            c[k+"_linked_reweighting_on_action"]+=t["belief"]["weight_shift"]>1e-12
        if m in ("linked","installed","current"):
            continue
        rel=relation(link["result"],res)
        c[f"{s}_linked_compared_{m}_{rel}"]+=1
        if (first:=when_changed(link,b)) is not None:
            assert ((n and n["at"]==first) or (t and t["at"]==first))
            c[f"{s}_linked_changed_{m}_{rel}"]+=1
            key=f"{s}_{m}_different_{rel}"
            ex.setdefault(key,dict(wave=w,case=b["case"],at=first,
                                  actions=(link["trace"][first]["at"]["action"],b["trace"][first]["at"]["action"]),
                                  learner=n,other=t,results={m:o["result"] for m,o in pool.items()},
                                  steps={m:len(o["trace"]) for m,o in pool.items()}))
    if s=="panel" and chosen!="current":
        t=actual(kept,d)
        if t and t["belief"]["extra_roots"]:
            c[f"adopted_{chosen}_uses_extra"]+=1
            r=relation(kept["result"],current["result"])
            c[f"adopted_{chosen}_uses_extra_{r}"]+=1
            ex.setdefault(f"adopted_{chosen}_uses_extra_{r}",dict(wave=w,root=kept["case"],
                              decision=t,result=kept["result"],old=current["result"]))


def summarize(z):
    c=Counter()
    e={}
    banks=defaultdict(dict)
    adopted=[]
    choices={}
    for n in z["events"]:
        k,r=n["kind"],n.get("role")
        if k=="composition":
            c[n["source"]+"_eligible"]+=1
            c[n["source"]+"_no_single_comparator"]+=n["offered"] is None
        elif k=="composition_answer":
            record(c,e,n)
            if n["source"]=="archive" and n["token"]==z["initial"]:
                c["exact_scope_archive_families"]+=1
        elif k=="inherit":
            assert c["exact_scope_archive_families"]==n["families"]
        elif k=="cycle":
            w=n["wave"]
            depth=len(adopted)
        elif k=="axis_question":
            c["fresh_axis_questions"]+=1
        elif k=="axis_answer":
            c["fresh_answer_"+n["axis"]]+=1
        elif k=="own_fact":
            x=n["receipt"]
            a=receipt(x["fact"])
            c["actual_selected_facts"]+=1
            c["actual_selected_direction"]+=a.direction
            c["actual_selected_estimate"]+=x["performed"]
        elif k=="run":
            c["episodes"]+=1
            c["steps"]+=len(n["trace"])
            c["paid_"+r.split("_",1)[0]]+=len(n["trace"])
            if r.startswith(("panel_","held_")):
                s,m=r.split("_",1)
                banks[w,s,depth,n["case"]][m]=n
            elif r=="ordinary":
                for d,m in enumerate(adopted):
                    a=actual(n,d)
                    if a and a["belief"]["extra_roots"]:
                        c[f"ordinary_actual_support_{m}"]+=1
                        if a["belief"]["weight_shift"]>1e-12:
                            c[f"ordinary_actual_reweighted_{m}"]+=1
                        e.setdefault(f"ordinary_actual_support_{m}",dict(wave=w,root=n["case"],
                                       decision=a,result=n["result"]))
        elif k=="adopt":
            m=n["decision"]["role"]
            choices[w]=m
            c["adopt_"+m]+=1
            if m!="current":
                adopted.append(m)
    for (w,s,depth,root),b in banks.items():
        score(c,b,s,w,depth,choices[w],e)
    return dict(seed=z["seed"],source=z["source_seed"],counts=c,examples=e)


def one(job):
    i,k,*args=job
    ps,plan,tag,p,nom,tried,own,raw,phases=restore(i,*args)
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,k,tag,raw["seed"])
    tape=Replay(z)
    checked=study(tape,ps,plan,tag,p,nom,tried,own,raw,phases,C,k,run=tape.run)
    assert normalize(checked)=={k:v for k,v in z.items() if k not in ("index","seed","source_seed")}
    return summarize(z)


def main():
    AN.mkdir()
    start,out=(json.loads((OUT/f"{k}.json").read_bytes()) for k in ("start","exit"))
    assert start["contract"]==C and out["code"]==0
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        rows=list(pool.map(one,jobs()))
    c=Counter()
    for z in rows:
        c.update(z["counts"])
    for k in ("episodes","steps"):
        assert c[k]==out["totals"][k]
    assert c["archive_eligible"]==C["archive_candidates"]
    for s in ("archive","fresh"):
        assert c[s+"_bought"]==out["totals"].get(s+"_join",0)==out["totals"].get(s+"_single",0)
        assert c[s+"_eligible"]==c[s+"_bought"]+c[s+"_no_single_comparator"]
        assert sum(c[s+"_joint_vs_extra_"+r] for r in REL)==c[s+"_bought"]
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])
    for stage,roles in (("panel",("current",*MODES)),("held",("current",*MODES,"installed"))):
        for m in roles:
            assert sum(c[f"{stage}_{m}_against_current_{x}"] for x in REL)==n*C[stage+"_each"]
        for m in ("base","single","flat"):
            assert sum(c[f"{stage}_linked_compared_{m}_{x}"] for x in REL)==n*C[stage+"_each"]
    by_life={}
    for m in ("current","base","single","flat","installed"):
        d=[z["counts"]["held_linked_both"]-z["counts"][f"held_{m}_both"] for z in rows]
        by_life[m]=dict(more=sum(v>0 for v in d),less=sum(v<0 for v in d),same=sum(v==0 for v in d),net=sum(d))
    write(AN/"summary.json",dict(counts=c,held_by_life=by_life,declared_inputs=len(start["inputs"])))
    write(AN/"per_life.json",rows)
    print(*(c[k] for k in ("episodes","steps","archive_bought","fresh_bought",
                          "held_linked_both","held_current_both")),flush=True)


if __name__=="__main__":
    main()
