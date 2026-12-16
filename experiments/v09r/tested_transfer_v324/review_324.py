"""Check world traces, chronology, real transfer evidence, and whole adoption without replaying physics."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_324 import (C,HERE,OUT,REPO,Drive,digest,jobs,move,proposal,normalize,read,recover,rr,
                     study,write,ARMS,MODES,matched,edge)
from review_320 import Tape
from audit_296 import physical,relation
from rfl_post_feedback_pairs_v322 import GAIN,LOSS,TRADE

AN=HERE/"analysis1"


class Replay(Tape):
    def __init__(self,z):
        super().__init__(z)
        self.reference={}
        self.model={}
        self.performance=Counter()

    def run(self,_,events,r,ps,plan,p,role):
        z=self.order.popleft()
        assert (z["case"],z["role"])==(r,role)
        physical(z,self.specs[str(r)])
        driver=Drive(r,ps,plan,p)
        t=rr(z).trace
        for j,o in enumerate(t):
            assert o.at.action==driver.act(j,o.at.x,o.at.base,t[:j])
        assert normalize(driver.route)==z["route"] and driver.old.old.old.old.old.base.base.base.core.fork==z["fork"]
        if role=="held_current":
            self.reference[r]=z
        elif role.startswith("held_") and role[5:] in MODES:
            self.model[role[5:]]=plan.layers[-1].brain
        elif role=="held_witness":
            i=len(plan.layers)-1
            w=proposal(z,i)
            original=self.reference[r]
            if w is None:
                assert original["trace"]==z["trace"] and original["result"]==z["result"]
            else:
                y=matched(original,z,w,i)
                counter=self.performance
                counter["witness_done"]+=1
                counter["witness_actual_"+relation(y.result,y.base)]+=1
                for m in MODES:
                    f,p,q0,q1=self.model[m].law(y.site,y.trial)
                    a=0. if m=="pooled" else f.weight
                    q=(1-a)*q0+a*q1
                    x=p[:,None]*q
                    g,l,h=map(float,(x[GAIN].sum(),x[LOSS].sum(),x[TRADE].sum()))
                    k="witness_"+m
                    law=dict(gain=g,loss=l,trade=h,same=1-g-l-h)
                    truth=relation(y.result,y.base)
                    counter[k+"_brier"]+=sum((v-(c==truth))**2 for c,v in law.items())
                    counter[k+"_scope_present"]+=f.scope is not None
                    if y.base==3:
                        counter[k+"_healthy_n"]+=1
                        counter[k+"_predicted_loss"]+=1-q[3,3]
                        counter[k+"_actual_loss"]+=y.result!=3
        events.append(z)
        return z


def compare(sum_,q,d,phase,selected,w,examples):
    common=q["current"]
    a=q["transfer"]
    b0=move(a,d)
    for role,z in q.items():
        fact=relation(z["result"],common["result"])
        key=phase+"_"+role
        sum_[key+"_vs_current_"+fact]+=1
        sum_[key+"_both"]+=z["result"]==3
        sum_[key+"_steps"]+=len(z["trace"])
        b1=move(z,d)
        if role!="current":
            sum_[key+"_did"]+=b1 is not None
            if fact!="same":
                assert b1 is not None
        if role in ("current","transfer","witness","installed"):
            continue
        rel=relation(a["result"],z["result"])
        slot=phase+"_transfer_vs_"+role
        sum_[slot+"_"+rel]+=1
        if a["trace"]!=z["trace"]:
            t=next(j for j,(x,y) in enumerate(zip(a["trace"],z["trace"],strict=False))
                   if x["at"]["action"]!=y["at"]["action"])
            assert a["trace"][:t]==z["trace"][:t]
            assert a["trace"][t]["at"]["x"]==z["trace"][t]["at"]["x"]
            how=("only_transfer" if b1 is None else "only_control" if b0 is None else
                 "same_time" if b0[0]==b1[0] else "different_time")
            sum_[slot+"_"+how+"_"+rel]+=1
            if phase=="held":
                examples.setdefault(role+"_"+how+"_"+rel,
                                    dict(case=a["case"],wave=w,t=t,transfer=b0,other=b1,
                                         public_at_change=a["trace"][t]["at"]["x"],
                                         outcomes={m:r["result"] for m,r in q.items()}))
        else:
            assert a["result"]==z["result"] and b0==b1
    if phase=="panel" and selected!="current":
        p=q[selected]
        hit=move(p,d)
        if hit is not None and relation(p["result"],common["result"])=="gain":
            sum_["kept_panel_"+selected+"_gain"]+=1
            examples.setdefault("panel_"+selected+"_gain",dict(case=p["case"],wave=w,action=hit,
                                original=common["result"],actual=p["result"]))


def readouts(z):
    s=Counter()
    ex={}
    stages={}
    all_rows=defaultdict(dict)
    kept=[]
    for e in z["events"]:
        k,role=e["kind"],e.get("role")
        if k=="cycle":
            wave=e["wave"]
            stage=stages[wave]=dict(depth=len(kept),ref={},paid={},feedback=[],sets={},nom={},sel="")
            token=e["token"]
        elif k=="conjectures":
            stage["scopes"]={tuple(a):b for a,b in e["scopes"]}
            s["conjectures"]+=len(e["scopes"])
            s["phases_with_conjectures"]+=bool(e["scopes"])
        elif k=="committed":
            stage["nom"]={q["site"]["root"]:q for q in e["offered"]}
            assert len(stage["nom"])==len(e["offered"])
            stage["sets"]={a:{q["want"]["site"]["root"]:q for q in questions} for a,questions in e["lists"].items()}
            assert len(set(map(len,stage["sets"].values())))==1
            s["nominations"]+=len(stage["nom"])
            s["equal_transfer_local"]+=len(set(stage["sets"]["transfer"])&set(stage["sets"]["local"]))
            s["equal_transfer_coverage"]+=len(set(stage["sets"]["transfer"])&set(stage["sets"]["coverage"]))
        elif k=="answer":
            a,y=e["arm"],e["fact"]
            root=y["site"]["root"]
            q=stage["sets"][a][root]
            assert y["trial"]==q["want"]["trial"] and y["site"]==q["want"]["site"]
            assert stage["nom"][root]==q["want"] and stage["ref"][root]["result"]==y["base"]
            if q["donor"] is not None:
                assert q["donor"]["site"]["root"]!=root
                s[a+"_actual_donor"]+=1
            rx=stage["paid"].setdefault(root,y)
            assert rx==y
            stage["feedback"].append((e,q))
            s[a+"_asked"]+=1
            s[a+"_steps_paid"]+=e["paid"]
            s[a+"_physical"]+=e["physical"]
            s[a+"_global_score_nonzero"]+=q["future"]>1e-12
            s[a+"_local_score_nonzero"]+=q["local"]>1e-12
            s[a+"_recipients_distinct_questions"]+=q["recipients"]
            s[a+"_own_changes"]+=e["old"]!=e["new"]
            s[a+"_other_changes"]+=len(e["other"])
            s[a+"_answers_swing_other"]+=bool(e["other"])
            s[a+"_answer_"+relation(y["result"],y["base"])]+=1
            s[a+"_supports_relative"]+=e["loglr"]>1e-12
            s[a+"_supports_pooled"]+=e["loglr"]<-1e-12
            if e["other"] and q["donor"] is not None:
                ex.setdefault(a+"_real_scope_update",
                             dict(wave=wave,case=root,question=q,actual=y,changes=e["other"],
                                  prior=e["w0"],posterior=e["w1"],answer_logratio=e["loglr"]))
        elif k=="source_answer":
            if e["source"]=="after_failure":
                assert e["fact"]["base"]!=3
            s["source_"+e["source"]]+=1
        elif k=="run":
            s["episodes"]+=1
            s["steps"]+=len(e["trace"])
            s["cost_"+role.split("_")[0]]+=len(e["trace"])
            if role=="scout":
                stage["ref"][e["case"]]=e
            elif role=="ordinary":
                for d,m in enumerate(kept):
                    b=move(e,d)
                    if b is not None:
                        s["ordinary_retained_"+m+"_did"]+=1
                        ex.setdefault("ordinary_"+m,dict(wave=wave,case=e["case"],action=b,
                                                       actual=e["result"],retained=token))
            elif role.startswith(("held_","panel_")):
                phase,m=role.split("_",1)
                all_rows[wave,phase,e["case"]][m]=e
        elif k=="adopt":
            m=e["decision"]["role"]
            stage["sel"]=m
            s["adopt_"+m]+=1
            if m!="current":
                kept.append(m)

    for w,h in stages.items():
        for e,q in h["feedback"]:
            a=e["arm"]
            for r,b0,b1 in e["other"]:
                assert r!=e["fact"]["site"]["root"]
                if r not in h["sets"][a]:
                    s[a+"_unbought_other_changes"]+=1
                    # Other arms can supply a physical same-prefix result without teaching this arm.
                    if r in h["paid"]:
                        v=h["paid"][r]
                        u,v2=v["site"]["action"],v["trial"]
                        if {b0,b1}=={u,v2}:
                            report=relation(v["result"],v["base"]) if b1==v2 else relation(v["base"],v["result"])
                            s[a+"_unbought_matched_"+report]+=1
        for a in ARMS:
            assert len(h["sets"][a])==len({e["fact"]["site"]["root"] for e,_ in h["feedback"] if e["arm"]==a})
    for (w,phase,r),q in all_rows.items():
        compare(s,q,stages[w]["depth"],phase,stages[w]["sel"],w,ex)
    return dict(seed=z["seed"],source=z["source_seed"],counts=s,examples=ex)


def one(j):
    i,k,*a=j
    ps,base,tag,p,v,f,parent=recover(i,*a)
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,k,tag,parent)
    tape=Replay(z)
    a=study(tape,ps,base,tag,p,v,f,C,k,run=tape.run)
    assert normalize(a)=={n:v for n,v in z.items() if n not in ("index","seed","source_seed")}
    s=readouts(z)
    s["counts"].update(tape.performance)
    return s


def main():
    AN.mkdir()
    start,end=(json.loads((OUT/f"{k}.json").read_bytes()) for k in ("start","exit"))
    assert start["contract"]==C and end["code"]==0
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        each=list(pool.map(one,jobs()))
    agg=Counter()
    for z in each:
        agg.update(z["counts"])
    assert agg["episodes"]==end["totals"]["episodes"] and agg["steps"]==end["totals"]["steps"]
    assert len({agg[a+"_asked"] for a in ARMS})==1
    for phase in ("panel","held"):
        n=C["life_count"]*len(C["worlds"])*len(C["zones"])*C[phase+"_each"]
        for m in ("current",*MODES):
            assert sum(agg[phase+"_"+m+"_vs_current_"+z] for z in ("gain","loss","trade","same"))==n
    lives={}
    for m in ("current","local","coverage","pooled"):
        a=[z["counts"]["held_transfer_both"]-z["counts"][f"held_{m}_both"] for z in each]
        lives[m]=dict(up=sum(v>0 for v in a),down=sum(v<0 for v in a),same=sum(v==0 for v in a),net=sum(a))
    write(AN/"summary.json",dict(counts=agg,life_both=lives,inputs=len(start["inputs"])))
    write(AN/"per_life.json",each)
    print(*(agg[k] for k in ("episodes","steps","conjectures","transfer_asked","transfer_other_changes",
                              "held_transfer_both","held_current_both")),flush=True)


if __name__=="__main__":
    main()

