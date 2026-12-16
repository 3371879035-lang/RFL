"""Review whole learned policies and the exact same prospectively chosen witness comparison."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_323 import (C,HERE,OUT,REPO,Drive,digest,jobs,move,nomination,normalize,read,recover,rr,
                     study,write,MODES,matched)
from review_320 import Tape
from audit_296 import physical,relation

AN=HERE/"analysis1"


class Replay(Tape):
    def __init__(self,z):
        super().__init__(z)
        self.before={}
        self.heads={}
        self.scores=Counter()

    def run(self,_,e,r,ps,plan,p,role):
        z=self.order.popleft()
        assert (z["case"],z["role"])==(r,role)
        physical(z,self.specs[str(r)])
        a=Drive(r,ps,plan,p)
        t=rr(z).trace
        for j,s in enumerate(t):
            assert a.act(j,s.at.x,s.at.base,t[:j])==s.at.action
        assert normalize(a.route)==z["route"] and a.old.old.old.old.base.base.base.core.fork==z["fork"]
        if role=="held_current":
            self.before[r]=z
        elif role.startswith("held_") and role[5:] in MODES:
            self.heads[role[5:]]=plan.layers[-1].reader
        elif role=="held_witness":
            d=len(plan.layers)-1
            q=nomination(z,d)
            if q is None:
                assert z["trace"]==self.before[r]["trace"] and z["result"]==self.before[r]["result"]
            else:
                f=matched(self.before[r],z,q,d)
                state=relation(f.result,f.base)
                self.scores["held_witness_bound"]+=1
                self.scores["held_witness_"+state]+=1
                self.scores["held_witness_healthy"]+=f.base==3
                self.scores["held_witness_healthy_actual_loss"]+=f.base==3 and f.result!=3
                for m in MODES:
                    v,*_=self.heads[m].law(f.site,f.trial,m=="diagonal")
                    p0=dict(gain=v.gain,loss=v.loss,trade=v.trade,same=1-v.gain-v.loss-v.trade)
                    key="witness_"+m
                    self.scores[key+"_brier"]+=sum((val-(k==state))**2 for k,val in p0.items())
                    if f.base==3:
                        self.scores[key+"_healthy_predicted_loss"]+=v.prior_harm
                        self.scores[key+"_healthy_unsupported"]+=v.healthy_pairs==0
                        self.scores[key+"_healthy_unsupported_loss"]+=v.healthy_pairs==0 and f.result!=3
        e.append(z)
        return z


def compare(s,rows,d,w,stage,adopted,examples):
    z=rows["current"]
    a=rows["targeted"]
    m=move(a,d)
    for role,b in rows.items():
        slot=stage+"_"+role
        s[slot+"_both"]+=b["result"]==3
        s[slot+"_steps"]+=len(b["trace"])
        s[slot+"_vs_current_"+relation(b["result"],z["result"])]+=1
        n=move(b,d)
        if role!="current":
            s[slot+"_acts"]+=n is not None
        if role in ("targeted","current","installed","witness"):
            continue
        rel=relation(a["result"],b["result"])
        edge=stage+"_targeted_vs_"+role
        s[edge+"_"+rel]+=1
        if a["trace"]!=b["trace"]:
            t=next(j for j,(u,v) in enumerate(zip(a["trace"],b["trace"],strict=False))
                   if u["at"]["action"]!=v["at"]["action"])
            assert a["trace"][:t]==b["trace"][:t]
            assert a["trace"][t]["at"]["x"]==b["trace"][t]["at"]["x"]
            kind=("targeted_only" if n is None else "other_only" if m is None else
                  "same_tick" if m[0]==n[0] else "different_tick")
            s[edge+"_"+kind+"_"+rel]+=1
            if stage=="held":
                examples.setdefault(role+"_"+kind+"_"+rel,dict(case=a["case"],wave=w,
                                    first_difference=t,seen=a["trace"][t]["at"]["x"],
                                    targeted_act=m,other_act=n,results={k:r["result"] for k,r in rows.items()}))
        else:
            assert m==n and a["result"]==b["result"]
    if stage=="panel" and adopted!="current":
        v=rows[adopted]
        if move(v,d) is not None and relation(v["result"],z["result"])=="gain":
            s["retained_"+adopted+"_panel_new_gain"]+=1
            examples.setdefault("retained_"+adopted+"_panel_gain",
                                dict(wave=w,case=z["case"],new=move(v,d),old=z["result"],actual=v["result"]))


def summarize(z):
    s=Counter()
    ex={}
    grouped=defaultdict(dict)
    kept=[]
    adopted=[]
    queue={}
    ref={}
    for e in z["events"]:
        kind=e["kind"]
        if kind=="cycle":
            w=e["wave"]
            token=e["token"]
            ref={}
        elif kind=="committed":
            assert len(e["lists"]["targeted"])==len(e["lists"]["coverage"])
            offered={o["site"]["root"]:o for o in e["offered"]}
            assert len(offered)==len(e["offered"])
            s["nominated"]+=len(offered)
            for root,o in offered.items():
                assert root in ref and ref[root]["role"]=="scout"
                s["nomination_"+o["reason"]]+=1
            qs={}
            for a,ll in e["lists"].items():
                qs[a]={q["want"]["site"]["root"]:q for q in ll}
                assert len(qs[a])==len(ll)
                for root,q in qs[a].items():
                    assert q["want"]==offered[root]
                    s[a+"_boundaries"]+=q["boundary"]
                    s[a+"_estimated_information"]+=q["info"]
                    s[a+"_missing_mass_paid"]+=q["missing"]
            queue=qs
            s["equal_paid_slot"]+=len(set(qs["targeted"]) & set(qs["coverage"]))
        elif kind=="answer":
            a=e["arm"]
            f=e["fact"]
            root=f["site"]["root"]
            q=queue[a].pop(root)
            assert (q["want"]["site"],q["want"]["trial"])==(f["site"],f["trial"])
            assert f["base"]==ref[root]["result"]
            k=relation(f["result"],f["base"])
            s[a+"_asked"]+=1
            s[a+"_steps_billed"]+=e["paid"]
            s[a+"_new_physics"]+=e["physical"]
            s[a+"_physical_"+k]+=1
            s[a+"_base_healthy"]+=f["base"]==3
            s[a+"_base_healthy_unsupported"]+=f["base"]==3 and q["estimate"]["healthy_pairs"]==0
            b=e["before"]!=e["after"]
            s[a+"_answered_changed_choice"]+=b
            s[a+"_answered_changed_choice_"+k]+=b
            if b:
                reason=f"{a}_{k}_changed"
                ex.setdefault(reason,dict(wave=w,case=root,q=q,base=f["base"],trial=f["result"],
                                           before=e["before"],after=e["after"]))
        elif kind=="failure_answer":
            s["shared_failure_questions"]+=1
            assert e["fact"]["base"]!=3
        elif kind=="run":
            s["episodes"]+=1
            s["steps"]+=len(e["trace"])
            role=e["role"]
            s["cost_"+role.split("_")[0]+"_steps"]+=len(e["trace"])
            if role=="scout":
                ref[e["case"]]=e
            elif role=="ordinary":
                s["ordinary_both"]+=e["result"]==3
                for d,m in enumerate(kept):
                    v=move(e,d)
                    if v:
                        s["ordinary_retained_"+m+"_new_act"]+=1
                        ex.setdefault("ordinary_"+m,dict(wave=w,case=e["case"],actual_move=v,
                                      actual_outcome=e["result"],installed=token))
            elif role.startswith(("panel_","held_")):
                stage,m=role.split("_",1)
                grouped[w,stage,e["case"]][m]=e
        elif kind=="adopt":
            assert all(not x for x in queue.values())
            m=e["decision"]["role"]
            s["adopt_"+m]+=1
            adopted.append(m)
            if m!="current":
                kept.append(m)
    for (w,stage,root),rows in grouped.items():
        d=sum(x!="current" for x in adopted[:w])
        compare(s,rows,d,w,stage,adopted[w],ex)
    return dict(seed=z["seed"],parent=z["source_seed"],total=s,examples=ex)


def one(job):
    i,k,*a=job
    ps,start,tag,p,v,f,parent=recover(i,*a)
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,k,tag,parent)
    q=Replay(z)
    r=study(q,ps,start,tag,p,v,f,C,k,run=q.run)
    assert normalize(r)=={k:v for k,v in z.items() if k not in ("seed","index","source_seed")}
    o=summarize(z)
    o["total"].update(q.scores)
    return o


def main():
    AN.mkdir()
    start,end=(json.loads((OUT/f"{x}.json").read_bytes()) for x in ("start","exit"))
    assert start["contract"]==C and end["code"]==0 and all(digest(REPO/k)==v for k,v in start["inputs"].items())
    agg=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        per=list(pool.map(one,jobs()))
    for o in per:
        agg.update(o["total"])
    assert (agg["episodes"],agg["steps"])==(end["totals"]["episodes"],end["totals"]["steps"])
    assert agg["targeted_asked"]==agg["coverage_asked"]
    for stage,n in (("held",C["held_each"]),("panel",C["panel_each"])):
        ct=n*len(C["zones"])*len(C["worlds"])*C["life_count"]
        for m in (*MODES,"current"):
            assert sum(agg[stage+"_"+m+"_vs_current_"+k] for k in ("gain","loss","trade","same"))==ct
    f={}
    for m in ("current","coverage","diagonal","no_answer"):
        x=[o["total"]["held_targeted_both"]-o["total"]["held_"+m+"_both"] for o in per]
        f[m]=dict(more=sum(v>0 for v in x),less=sum(v<0 for v in x),same=sum(v==0 for v in x),net=sum(x))
    write(AN/"summary.json",dict(counts=agg,per_life_both=f,inputs=len(start["inputs"])))
    write(AN/"per_life.json",per)
    print(*(agg[x] for x in ("episodes","steps","held_targeted_both","held_current_both",
                              "targeted_answered_changed_choice","held_witness_bound")),flush=True)


if __name__=="__main__":
    main()

