"""Check archived world dynamics, censored feedback, chronology, direct action contrasts, and retention."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_322 import (C,HERE,OUT,REPO,Drive,digest,jobs,move,sites,normalize,read,recover,rr,study,write)
from review_320 import Tape
from audit_296 import physical,relation

AN=HERE/"analysis1"


class Replay(Tape):
    def __init__(self,z):
        super().__init__(z)
        self.pretrial=Counter()
        self.reference=None

    def run(self,_,e,r,ps,plan,p,role):
        z=self.order.popleft()
        assert (z["case"],z["role"])==(r,role)
        physical(z,self.specs[str(r)])
        d=Drive(r,ps,plan,p)
        t=rr(z).trace
        for j,s in enumerate(t):
            assert d.act(j,s.at.x,s.at.base,t[:j])==s.at.action
        assert normalize(d.route)==z["route"] and d.old.old.old.base.base.base.core.fork==z["fork"]
        if role=="practice_current":
            self.reference=z
        elif role=="practice_trial":
            a=self.reference
            n=len(plan.layers)-1
            assert a["case"]==r
            if (m:=move(z,n)) is not None:
                t,u,b=m
                q=next(s for s in sites(a,n) if s.tick==t)
                assert q.action==u
                kind=relation(z["result"],a["result"])
                for regime in ("paired","marginal","unadjusted","stale"):
                    p=plan.layers[-1].reader.read(q,b,regime)
                    law=dict(gain=p.gain,loss=p.loss,trade=p.trade,same=1-p.gain-p.loss-p.trade)
                    self.pretrial[f"practice_forecast_{regime}_n"]+=1
                    self.pretrial[f"practice_forecast_{regime}_brier_sum"]+=sum(
                        (v-int(k==kind))**2 for k,v in law.items())
                    self.pretrial[f"practice_forecast_{regime}_supported"]+=p.samples>0

        e.append(z)
        return z


COMPS=("current","marginal","unadjusted","stale","coverage")


def details(a,b,d):
    data=move(a,d),move(b,d)
    pa,pb=data
    if a["trace"]==b["trace"]:
        assert a["result"]==b["result"] and pa==pb
        return "same_acts",None
    t=next(j for j,(x,y) in enumerate(zip(a["trace"],b["trace"],strict=False))
           if x["at"]["action"]!=y["at"]["action"])
    assert a["trace"][:t]==b["trace"][:t]
    assert a["trace"][t]["at"]["x"]==b["trace"][t]["at"]["x"]
    role=("only_paired" if pb is None else "only_other" if pa is None else
          "same_time_two_actions" if pa[0]==pb[0] else "different_time")
    return role,t


def measure(rows,stats,d,w,tag,examples,adopt):
    a,b=rows["paired"],rows["current"]
    aa=move(a,d)
    for m,u in rows.items():
        k=tag+"_"+m
        stats[k+"_both"]+=u["result"]==3
        stats[k+"_steps"]+=len(u["trace"])
        stats[k+"_vs_current_"+relation(u["result"],b["result"])]+=1
        if m!="current":
            acted=move(u,d)
            stats[k+"_acted"]+=acted is not None
        if m=="installed" or m=="paired":
            continue
        rel=relation(a["result"],u["result"])
        stats[tag+"_paired_vs_"+m+"_"+rel]+=1
        role,t=details(a,u,d)
        stats[tag+"_paired_vs_"+m+"_"+role+"_"+rel]+=1
        if role!="same_acts" and tag=="held":
            v=move(u,d)
            examples.setdefault("held_"+m+"_"+role+"_"+rel,
                                dict(case=a["case"],wave=w,first_difference=t,
                                     before=a["trace"][t-1],seen=a["trace"][t]["at"]["x"],
                                     paired_move=aa,reference_move=v,
                                     outcomes={k:z["result"] for k,z in rows.items()}))
    if tag=="panel" and adopt!="current":
        mv=move(rows[adopt],d)
        if mv and relation(rows[adopt]["result"],b["result"])=="gain":
            stats["retained_panel_"+adopt+"_gave_useful_act"]+=1
            examples.setdefault("panel_"+adopt+"_actual_gain",
                                dict(case=a["case"],wave=w,move=mv,
                                     outcomes={k:z["result"] for k,z in rows.items()}))


def summarizes(z):
    v=Counter()
    ex={}
    adoptions=[]
    installed=[]
    panel_choices={}
    groups=defaultdict(dict)
    wanted=False
    q={}
    actual={}
    w=None
    for e in z["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            active=e["token"]
            actual={}
        elif k=="pool":
            v["failure_eligible"]+=e["count"]
            v["failure_scheduled"]+=len(e["chosen"])
            wanted=set(e["chosen"])
        elif k=="query":
            arm=e["arm"]
            y=e["site"]
            root=y["root"]
            assert root in wanted and actual[root]["result"]!=3
            a,b=(e[c]["gain"]-e[c]["loss"]-e[c]["trade"]>1e-12 for c in ("paired","marginal"))
            v["query_"+arm]+=1
            v["query_"+arm+"_disagreed"]+=a!=b
            v["query_"+arm+"_new_physical"]+=e["physical"]
            q[arm]=(y,e["trial"],a!=b)
        elif k=="receipt":
            f=e["fact"]
            arm=e["arm"]
            s=f["site"]
            reason=relation(f["result"],f["base"])
            v["received_"+arm+"_"+reason]+=1
            v["bill_"+arm]+=e["paid"]
            v["source_"+e["source"]+"_base_"+str(f["base"])]+=1
            if e["source"]=="after_failure":
                v["answer_"+arm+"_changed_choice"]+=e["pre"]!=e["post"]
                spec,action,disagree=q[arm]
                assert spec==s and action==f["trial"]
                if disagree and e["pre"]!=e["post"]:
                    v["answer_"+arm+"_resolved_disagreement"]+=1
                    ex.setdefault("learned_from_"+arm,dict(wave=w,case=s["root"],fact=f,
                                  prior=e["pre"],after=e["post"]))
            else:
                assert e["source"]=="prospective" and arm=="shared"
        elif k=="run":
            r=e["role"]
            v["episodes"]+=1
            v["steps"]+=len(e["trace"])
            v["cost_"+r.split("_")[0]]+=len(e["trace"])
            if r=="diagnose_current":
                actual[e["case"]]=e
            if r=="ordinary":
                v["ordinary_both"]+=e["result"]==3
                for d,m in enumerate(installed):
                    b=move(e,d)
                    if b:
                        v["ordinary_retained_"+m+"_act"]+=1
                        ex.setdefault("ordinary_"+m,dict(wave=w,case=e["case"],move=b,
                                      actual_outcome=e["result"],installed=active))
            if r.startswith(("panel_","held_")):
                f,m=r.split("_",1)
                groups[w,f,e["case"]][m]=e
        elif k=="adopt":
            m=e["decision"]["role"]
            panel_choices[w]=m
            adoptions.append(m)
            v["adopt_"+m]+=1
            if m!="current":
                installed.append(m)
    for (w,tag,case),group in groups.items():
        d=sum(x!="current" for x in adoptions[:w])
        measure(group,v,d,w,tag,ex,panel_choices[w])
    return dict(seed=z["seed"],source=z["source_seed"],final=z["final"],counts=v,examples=ex)


def one(job):
    i,s,*args=job
    ps,base,tag,p,old,facts,prior=recover(i,*args)
    z=read(OUT/"data"/f"{s}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,s,tag,prior)
    q=Replay(z)
    a=study(q,ps,base,tag,p,old,facts,C,s,run=q.run)
    assert normalize(a)=={k:v for k,v in z.items() if k not in ("seed","index","source_seed")}
    out=summarizes(z)
    out["counts"].update(q.pretrial)
    return out


def main():
    AN.mkdir()
    start,end=(json.loads((OUT/f"{x}.json").read_bytes()) for x in ("start","exit"))
    assert start["contract"]==C and end["code"]==0 and all(digest(REPO/k)==v for k,v in start["inputs"].items())
    v=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        people=list(pool.map(one,jobs()))
    for z in people:
        v.update(z["counts"])
    assert (v["episodes"],v["steps"])==(end["totals"]["episodes"],end["totals"]["steps"])
    lives={}
    for x in COMPS:
        p=[z["counts"]["held_paired_both"]-z["counts"][f"held_{x}_both"] for z in people]
        lives[x]=dict(more=sum(q>0 for q in p),less=sum(q<0 for q in p),same=sum(q==0 for q in p),
                      net=sum(p))
    write(AN/"summary.json",dict(counts=v,life_both=lives,inputs=len(start["inputs"])))
    write(AN/"per_life.json",people)
    print(v["episodes"],v["steps"],v["held_paired_both"],v["held_current_both"],
          v["held_paired_vs_marginal_same_time_two_actions_gain"],
          v["held_paired_vs_marginal_same_time_two_actions_loss"],flush=True)


if __name__=="__main__":
    main()

