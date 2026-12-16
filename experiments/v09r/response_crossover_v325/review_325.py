"""Review stored first/continuation factorial data, real decisions and claims of ordinary reuse."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_325 import (C,HERE,OUT,REPO,Drive,digest,jobs,decision,MODES,normalize,read,recover,rr,study,
                     write,KEEP,OBSERVE,CHANGE_FOLLOW)
from rfl_recurrence import subset_value
from review_320 import Tape
from audit_296 import physical,relation

AN=HERE/"analysis1"
MATCH=("first_only","immediate","blind")


class Replay(Tape):
    def run(self,_,e,r,ps,plan,p,role):
        z=self.order.popleft()
        assert (z["case"],z["role"])==(r,role)
        physical(z,self.specs[str(r)])
        v=Drive(r,ps,plan,p)
        t=rr(z).trace
        for j,s in enumerate(t):
            assert v.act(j,s.at.x,s.at.base,t[:j])==s.at.action
        assert normalize(v.route)==z["route"] and v.old.old.old.old.old.old.base.base.base.core.fork==z["fork"]
        e.append(z)
        return z


def changes(row,d):
    return tuple((t["at"],t["prior"],t["action"]) for q in row["route"]
                 for t in q["decisions"] if t["layer"]==d and t["prior"]!=t["action"])


def actual_match(a,b,d):
    x,y=decision(a,d,"entry"),decision(b,d,"entry")
    assert x==y
    if not x or x["program"] not in (OBSERVE,CHANGE_FOLLOW):
        assert a["trace"]==b["trace"] and a["result"]==b["result"]
        return None
    t=x["at"]
    assert a["trace"][:t+1]==b["trace"][:t+1]
    u,v=decision(a,d,"tail"),decision(b,d,"tail")
    assert (u is None)==(v is None)
    if u is None:
        assert a["trace"]==b["trace"]
        return None
    assert (u["at"],u["opened"],u["first"],u["feedback"],u["current"],u["prior"])==(
            v["at"],v["opened"],v["first"],v["feedback"],v["current"],v["prior"])
    assert u["at"]==t+1
    if u["action"]==v["action"]:
        assert a["trace"]==b["trace"] and a["result"]==b["result"]
        return None
    return dict(first=x,live=u,comparison=v)


def whole(c,q,d,w,stage,chosen,ex):
    base=q["current"]
    a=q["live"]
    for m,r in q.items():
        basename=stage+"_"+m
        c[basename+"_both"]+=r["result"]==3
        c[basename+"_steps"]+=len(r["trace"])
        c[basename+"_vs_current_"+relation(r["result"],base["result"])]+=1
        if m!="current":
            e=decision(r,d,"entry")
            if e:
                c[basename+"_mode_"+str(e["program"])]+=1
            k=changes(r,d)
            c[basename+"_actual_modified"]+=bool(k)
            z=decision(r,d,"tail")
            c[basename+"_really_changed_tail"]+=bool(z and z["action"]!=z["prior"])
        if m in ("current","live","installed"):
            continue
        rel=relation(a["result"],r["result"])
        c[stage+"_live_vs_"+m+"_"+rel]+=1
        if m in MATCH:
            if (v:=actual_match(a,r,d)) is not None:
                c[stage+"_opened_action_diff_"+m+"_"+rel]+=1
                if stage=="held":
                    ex.setdefault("actual_tail_"+m+"_"+rel,dict(wave=w,case=a["case"],decision=v,
                                  outcomes={n:u["result"] for n,u in q.items()}))
    if stage=="panel" and chosen!="current" and relation(q[chosen]["result"],base["result"])=="gain":
        z=decision(q[chosen],d,"tail")
        if z and z["action"]!=z["prior"]:
            c["adopted_panel_"+chosen+"_actual_tail_gain"]+=1
            ex.setdefault("panel_retained_tail_"+chosen,dict(case=base["case"],wave=w,
                                 entry=decision(q[chosen],d,"entry"),tail=z,
                                 actual=q[chosen]["result"],base=base["result"]))


def summarize(q):
    c=Counter()
    ex={}
    modes=[]
    answers={}
    pools=defaultdict(dict)
    for n in q["events"]:
        k,role=n["kind"],n.get("role")
        if k=="cycle":
            w=n["wave"]
            token=n["token"]
            ordinary={}
            question={}
        elif k=="tail_question":
            question[n["root"]]=n
            assert n["action"] not in (n["a"]["normal"],n["b"]["normal"])
            c["actual_prompt_disagrees_on_tail"]+=n["criterion"][0]
        elif k=="tail_fact":
            f=n["record"]
            c["followup_facts"]+=1
            c["followup_fact_"+relation(f["altered"],f["base"])]+=1
            assert f["next"]["normal"]!=f["second"]
        elif k=="first_fact":
            f=n["fact"]
            root=f["site"]["root"]
            if n["source"]=="after_failure":
                assert ordinary[root]["result"]!=3
            c["first_pairs"]+=1
            c["first_pairs_"+n["source"]]+=1
            c["first_default_"+relation(f["result"],f["base"])]+=1
            if n["crossed"] is None:
                assert root not in question
                c["not_crossed"]+=1
                continue
            x=n["crossed"]
            r=question[root]
            assert x["second"]==r["action"]
            a,b,u,v=x["results"]
            assert (a,b)==(f["base"],f["result"])
            p,q0=subset_value(a,b),subset_value(u,v)
            c["crossed"]+=1
            c["cross_"+str(p)+"_to_"+str(q0)]+=1
            c["cross_first_effect_changed"]+=(p!=q0)
            c["cross_opened_after_both_firsts"]+=r["a"]["normal"]!=r["b"]["normal"]
            if p*q0<0:
                c["cross_opposite"]+=1
                ex.setdefault("cross_opposite_"+str(p)+"_to_"+str(q0),
                              dict(wave=w,case=root,source=n["source"],policy=f["site"],
                                   alternative=f["trial"],question=r,real_terms=x["results"]))
            if relation(v,b)=="gain" and relation(b,a)!="gain" and relation(v,a)=="gain":
                c["altered_tail_rescued_vs_original"]+=1
                ex.setdefault("tail_rescued_vs_original",
                              dict(wave=w,case=root,alternative=f["trial"],question=r,
                                   original_goal=a,uncorrected=b,clamped_original=u,corrected=v))
        elif k=="rehearsal":
            a,b,r,v=n["body"]["results"]
            c["completed_practice_menu"]+=1
            for m,y in (("one_change",b),("wait_and_act",r),("change_then_react",v)):
                c["practice_"+m+"_"+relation(y,a)]+=1
        elif k=="run":
            c["episodes"]+=1
            c["steps"]+=len(n["trace"])
            c["cost_"+role.split("_")[0]]+=len(n["trace"])
            if role=="diagnose_current":
                ordinary[n["case"]]=n
            if role=="ordinary":
                c["ordinary_both"]+=n["result"]==3
                for d,m in enumerate(modes):
                    z=decision(n,d,"tail")
                    if z and z["action"]!=z["prior"]:
                        c["ordinary_retained_"+m+"_changed_tail"]+=1
                        ex.setdefault("ordinary_retained_"+m,dict(wave=w,case=n["case"],token=token,
                                                       entry=decision(n,d,"entry"),tail=z,outcome=n["result"]))
            if role.startswith(("panel_","held_")):
                p,m=role.split("_",1)
                pools[w,p,n["case"]][m]=n
        elif k=="adopt":
            m=n["decision"]["role"]
            answers[w]=m
            c["adopt_"+m]+=1
            if m!="current":
                modes.append(m)
    for (w,phase,root),p in pools.items():
        d=sum(answers[j]!="current" for j in range(w))
        whole(c,p,d,w,phase,answers[w],ex)
    return dict(seed=q["seed"],source=q["source_seed"],counts=c,examples=ex)


def one(job):
    i,k,*args=job
    ps,plan,tag,p,v,f,parent=recover(i,*args)
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,k,tag,parent)
    a=Replay(z)
    row=study(a,ps,plan,tag,p,v,f,C,k,run=a.run)
    assert normalize(row)=={x:s for x,s in z.items() if x not in ("index","seed","source_seed")}
    return summarize(z)


def main():
    AN.mkdir()
    start,exit=(json.loads((OUT/f"{m}.json").read_bytes()) for m in ("start","exit"))
    assert start["contract"]==C and exit["code"]==0
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    c=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        rows=list(pool.map(one,jobs()))
    for x in rows:
        c.update(x["counts"])
    assert all(c[k]==exit["totals"][k] for k in ("steps","episodes"))
    assert c["followup_facts"]==2*c["crossed"]
    assert c["crossed"]+c["not_crossed"]==c["first_pairs"]
    for s in ("held","panel"):
        n=C["life_count"]*len(C["worlds"])*len(C["zones"])*C[s+"_each"]
        for m in (*MODES,"current"):
            assert sum(c[s+"_"+m+"_vs_current_"+r] for r in ("gain","loss","trade","same"))==n
    u={}
    for m in ("current","first_only","blind","immediate","direct"):
        delta=[s["counts"]["held_live_both"]-s["counts"][f"held_{m}_both"] for s in rows]
        u[m]=dict(more=sum(x>0 for x in delta),less=sum(x<0 for x in delta),same=sum(x==0 for x in delta),
                  net=sum(delta))
    write(AN/"summary.json",dict(counts=c,by_life_both=u,inputs=len(start["inputs"])))
    write(AN/"per_life.json",rows)
    print(*(c[k] for k in ("episodes","steps","crossed","cross_opposite","held_live_both","held_current_both")),flush=True)


if __name__=="__main__":
    main()

