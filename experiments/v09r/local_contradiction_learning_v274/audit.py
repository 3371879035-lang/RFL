"""Independently check localized proposal evidence, actual replies, and kept policies."""
from collections import Counter,defaultdict
from fractions import Fraction
from importlib.util import module_from_spec,spec_from_file_location
from math import exp,factorial,isclose,log,prod
from pathlib import Path
import gzip,hashlib,json

from local_head import LocalLearner,Learner,origins,cut,nested,plan
from boundary import V272,dlt

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"contract.json").read_bytes());A=C["arms"];M=A[1];H=C["horizon"]
s=spec_from_file_location("relative_plan_verifier_v272",V272/"audit.py")
V=module_from_spec(s);s.loader.exec_module(V)
R=V.R;canon=V.canon;paired=V.paired


def load(p):return json.loads(p.read_bytes())


def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)


def close(a,b):return isclose(a,b,abs_tol=1e-12,rel_tol=1e-11)

def scope(h,x):
    if isinstance(h[0],str):
        _,p,b,g=h
        y=scope(p,x)
        return scope(g,x) if y==b else y
    i,j,t,s=h
    return bool(s)==(2*(x[i]-(x[j] if j>=0 else 0))<=t)

def read_policy(a,x):
    if a.get("kind")!="local-scope":return V.interpret(a,x)
    d,o=(V.interpret(a[k],x) for k in ("D","O"))
    return o if (d,o)==tuple(map(plan,a["pair"])) and scope(a["rule"],x) else d

def update(a,identity,t,r,results,proof,st,events):
    row=a.note(identity,t,r,*results)
    prior=a.table()
    birth=dict(getattr(a,"birth",{}))
    after=a.respond(row) if isinstance(a,LocalLearner) else {"new_support":[],"opened":None}
    assert canon(after)==proof
    x=row["atoms"]
    for h in after["new_support"]:
        assert h in birth and scope(h,x)!=scope(birth[h],x)
        assert row["y"]!=1 and scope(h,x)==(row["y"]==2)
        st["children_with_independent_factual_support"]+=1
    st["actual_supporting_retests"]+=int(bool(after["new_support"]))
    if g:=after["opened"]:
        by={p["id"]:p for p in a.rows};d,o=[by[k] for k in g["pair"]]
        assert d["y"]==0 and o["y"]==2 and identity in g["pair"] and d["id"]!=o["id"]
        assert len(g["children"])>0 and all(scope(h,d["atoms"])==scope(h,o["atoms"]) for h,n,s,p in prior)
        assert [scope(h,x) for h,n,s,p in prior]==g["same_old_outputs"]
        assert len(g["children"])==len(set(g["children"]))
        old={h:p for h,n,s,p in prior};now={h:p for h,n,s,p in a.table()}
        group=[g["parent"],*g["children"]]
        assert all(close(now[h],old[g["parent"]]/len(group)) for h in group)
        assert all(close(now[k],m) for k,m in old.items() if k!=g["parent"])
        for h in g["children"]:
            assert h not in birth and not a.backed(h) and not scope(h,d["atoms"]) and scope(h,o["atoms"])
        st.update(opened=1,opened_while_others_supported=int(g["old_options_still_supported"]),
                  children=len(g["children"]))
        events.append(dict(opened=canon(g),real_observation=identity,new_y=row["y"]))
    return row


def predictive(learner,x):
    rows=[]
    for h in learner.cuts:
        n=[[0,0,0],[0,0,0]]
        for r in learner.rows:n[int(scope(h,r["atoms"]))][r["y"]]+=1
        prob=prod(Fraction(2*prod(factorial(k) for k in c),factorial(sum(c)+2)) for c in n)
        rows.append((h,n,float(prob)*exp(getattr(learner,"adjust",{}).get(h,0.))))
    z=sum(w for _,__,w in rows)
    joint=[[Fraction(0) for _ in range(3)] for _ in range(2)]
    for h,n,w in rows:
        j=int(scope(h,x))
        for y in range(3):
            joint[j][y]+=w/z*Fraction(1+n[j][y],sum(n[j])+3)
    a=[sum(v) for v in joint]
    b=[sum(x) for x in zip(*joint)]
    mi=sum(float(p)*log(float(p/a[i]/b[j])) for i,row in enumerate(joint)
               for j,p in enumerate(row) if p)
    return (float(a[1]),[float(w) for w in b],max(0.,mi))


def review(z,start,roles,cmp,held,records):
    assert canon(start)==z["origin"]
    agent={m:(LocalLearner if m==M else Learner)(start) for m in A};live={m:q.base for m,q in agent.items()}
    known=agent[M];seen=set();counts=Counter(lives=1);persist={m:{} for m in A}
    h0=cut(start["structure"]["cases"][0]["test"]);event_log={m:[] for m in A}

    def eligibility(r):
        if r["point"] is None:return False
        x=r["point"]["atoms"]
        return (read_policy(known.D.state(),x),read_policy(known.O.state(),x))==known.pair

    def capture(name,data,region):
        s=[r for k in ("ordinary","searches") for r in data[k]];ids={r["id"] for r in s}
        assert len(ids)==len(s) and not ids&seen;seen.update(ids)
        for r in s:
            p,b,x=r["prefix"],r["alternatives"],r["point"]
            assert len(p)==r["at"] and r["steps"]==len(p)+len(b)-int(bool(x and b))
            assert r["map"] in (range(90109,90113) if region=="shift" else range(90101,90109))
            if r["complete"]:R.physical(p,H)
            if x:
                assert not r["complete"] and x["atoms"][10:]==R.values(x["public"]) and x["atoms"][130]==r["at"]
                assert R.applies(start["original_rule"],x["atoms"])
                if b:assert b[-1]==p[-1]
        counts[name+"_prefix_steps"]+=sum(r["steps"] for r in s)
        return {r["id"]:r for r in s}

    def trace(raw,v,p):
        path=raw["prefix"]+v["suffix"];R.physical(path,H)
        x=raw["point"];w=read_policy(p.state(),x["atoms"]) if x else None
        assert (plan(v["chosen"]) if v["chosen"] is not None else None)==w
        assert p.id==v["actor"] and v["steps"]==len(v["suffix"])
        assert v["req"]==[not path[-1][-2],any(r[3] for r in path)]
        positions={}
        for r in v["triggers"]:
            if r["explicit"]:assert r["t"]==0 and tuple(r["word"])==w[0]
            else:assert r["t"]>=20 and r["word"]==start["macro"] and w[1]
            positions.update({i+r["t"]:a for i,a in enumerate(r["word"]) if i+r["t"]<v["steps"]})
        assert positions=={i:a for i,a,b in v["slots"]}
        assert all(v["suffix"][i][0]==(b%8+a%8)%8+8*(a//8) for i,a,b in v["slots"])

    def validate(name,region,d,roles_,target=None):
        c=d["capture"];raw=capture(name,c,region);played=d["played"]
        f=[r for r in c["searches"] if r["point"]] if target is None else [
            r for r in c["searches"] if eligibility(r)][:target]
        assert [q["task"] for q in played]==[r["id"] for r in c["ordinary"]+f]
        for q in played:
            assert set(q["results"])==set(roles_)
            for m,r in q["results"].items():trace(raw[q["task"]],r,roles_[m])
        a=[r for t in played for r in t["results"].values()]
        counts.update({name+"_tasks":len(played),name+"_runs":len(a),
                       name+"_suffix_steps":sum(x["steps"] for x in a)})
        return raw

    els="shift" if start["layout"]=="old" else "old"
    phases=(start["layout"],els,els,start["layout"])
    for t,c in enumerate(z["life"]):
        ph=phases[t]
        assert (t,ph)==(c["cycle"],c["layout"]) and canon({m:r.state() for m,r in live.items()})==c["before"]
        counts["cycles"]+=1
        x=validate("deployment",ph,c["deployment"],live)
        for q in c["deployment"]["played"]:
            v=x[q["task"]]["point"]
            if not v:continue
            for m,w in q["results"].items():
                p=persist[m].get(live[m].id)
                if p is not None and plan(w["chosen"])!=read_policy(known.original.state(),v["atoms"]):
                    roles[m]["later_action_changes"]+=1
                    roles[m]["later_local_action_changes"]+=int(p["kind"]=="local evidence")
                    p["used_afterward"]+=1
                    if "example_later" not in p:
                        p["example_later"]=dict(cycle=t,task=q["task"],actual=w["chosen"],requirements=w["req"])

        p=c["practice"];frames=capture("practice",p["capture"],ph)
        pool=[r for r in p["capture"]["searches"] if eligibility(r)]
        assert [r["id"] for r in pool]==p["eligible"]
        nominees={};deferred={}
        for m in A:
            a=agent[m];st=roles[m];ready=pool[:];played=p["played"][m]
            assert len(played)==min(len(ready),C["practice"]["max_pairs"])
            st.update(cycles_with_eligible=int(bool(ready)),
                      cycles_with_initial_dispute=int(any(predictive(a,r["point"]["atoms"])[2]>1e-12 for r in ready)))
            for j,e in enumerate(played):
                assert e["available"]==[r["id"] for r in ready] and e["first"]==ready[0]["id"]
                forecasts=[predictive(a,r["point"]["atoms"]) for r in ready]
                for (action,sign,mi),r in zip(forecasts,e["predictions"],strict=True):
                    assert close(action,r["other_mass"]) and close(mi,r["mi"])
                    assert all(close(x,y) for x,y in zip(sign,r["prediction"],strict=True))
                i=max(range(len(ready)),key=lambda k:round(e["predictions"][k]["mi"],12))
                r=ready.pop(i);assert r["id"]==e["task"]
                before=a.table();assert canon(before)==e["before"]
                for run,p0 in zip(e["played"],(a.D,a.O),strict=True):trace(r,run,p0)
                prior_birth=dict(getattr(a,"birth",{}));spot=r["point"]["atoms"]
                st["distinct_local_trials"]+=int(any(scope(h,spot)!=scope(p,spot) for h,p in prior_birth.items()))
                row=update(a,f'probe/{t}/{r["id"]}',t,r,[v["req"] for v in e["played"]],e["new_hypotheses"],st,event_log[m])
                assert canon(row)==e["fact"] and canon(a.table())==e["after"]
                side,sign,mi=forecasts[i]
                st.update(real_probes=1,not_earliest=int(i!=0),output_disputes=int(1e-12<side<1-1e-12),
                          useful_disputes=int(mi>1e-12),mi_total=mi,
                          actual_direction=int(row["y"]!=1),
                          disputed_direction=int(1e-12<side<1-1e-12 and row["y"]!=1))
            counts.update({m+"_practice_pairs":len(played),m+"_practice_steps":sum(
                q["steps"] for d in played for q in d["played"])})
            h,k=a.draft(t)
            v=a.policy(h);nominees[m]=v
            assert dict(cut=canon(h),kind=k,policy=canon(v.state()))==c["draft"][m]
            st.update(nominations_changed_from_original=int(h!=h0),
                      relative_changed_from_original=int(h is not None and h!=h0),
                      new_relative_cut=int(k=="new from paired evidence"),uncombined_nomination=int(h is None),
                      nominated_local=int(k=="local evidence"))
            deferred[m]=dict(seed=z["seed"],ancestor=start["seed"],source_cycle=start["cycle"],cycle=t,
                             arm=m,original_cut=h0,new_cut=h,kind=k,opened=event_log[m][:],practice=[dict(task=q["task"],fact=q["fact"],
                             selected_mi=q["predictions"][q["available"].index(q["task"])]["mi"],
                             targets=q["available"]) for q in played],used_afterward=0)

        v=c["validation"];ps={"fixed_original":known.original,"uncombined_D":known.D}
        same={m:nominees[m].id==live[m].id for m in A};assert v["same"]==same
        for m in A:
            ps[m+"/current"]=live[m]
            if not same[m]:ps[m+"/nomination"]=nominees[m]
        vc=validate("validation",ph,v,ps,C["validation"]["max_relevant"])
        counts["read_only_validation_steps_included"]+=sum(q["results"][k]["steps"] for q in v["played"]
                                                          for k in ("fixed_original","uncombined_D"))
        keep={}
        for m in A:
            changes=[];out=[];nod=m+("/current" if same[m] else "/nomination");st=roles[m];diff=[]
            feedback=v["feedback"][m];i=0;local_change=bool(deferred[m]["new_cut"] and nested(deferred[m]["new_cut"]))
            parent_policy=agent[m].policy(deferred[m]["new_cut"][1]) if local_change else None
            for q in v["played"]:
                r=q["results"];old=r[m+"/current"];cand=r[nod];f=vc[q["task"]];z0=r["fixed_original"]
                paired(cmp[m],z0,cand)
                if cand["suffix"]!=z0["suffix"]:
                    diff.append(dict(task=q["task"],original=z0["req"],candidate=cand["req"],
                                     choices=[z0["chosen"],cand["chosen"]]))
                if parent_policy is not None and eligibility(f):
                    x=f["point"]["atoms"];g=read_policy(parent_policy.state(),x);y=plan(cand["chosen"])
                    if g!=y:
                        found=next((a for a in r.values() if plan(a["chosen"])==g),None)
                        st["valid_local_differs_from_parent"]+=1
                        if found is not None:
                            d=dlt(found["req"],cand["req"])
                            st.update(valid_local_vs_parent_real=1,local_repairs_vs_parent=int(1 in d and -1 not in d),
                                      local_harms_vs_parent=int(-1 in d))
                if same[m]:continue
                changes+=dlt(old["req"],cand["req"])
                if eligibility(f):
                    h=plan(old["chosen"]),plan(cand["chosen"])
                    if h in (known.pair,known.pair[::-1]):
                        a,b=(old,cand) if h==known.pair else (cand,old)
                        v0=feedback[i]["new_hypotheses"];i+=1
                        fact=update(agent[m],f'whole/{t}/{q["task"]}',t,f,[a["req"],b["req"]],v0,st,event_log[m])
                        out.append(dict(fact=fact,new_hypotheses=v0))
            keep[m]=not same[m] and 1 in changes and -1 not in changes
            assert canon(out)==v["feedback"][m]
            st.update(kept=int(keep[m]),physically_updated_candidate=int(not same[m]),
                      different_from_original_actual=int(bool(diff)),
                      kept_changed_relative=int(keep[m] and deferred[m]["new_cut"] not in (h0,None)),
                      kept_local=int(keep[m] and local_change),
                      learned_whole_pairs=len(out))
            counts[m+"_whole_feedback_pairs"]+=len(out)
            if deferred[m]["new_cut"]!=h0 or diff:
                e=deferred[m]
                e.update(kept=keep[m],validation_changes=diff)
                records.append(e)
                if keep[m]:persist[m][nominees[m].id]=e
            if keep[m]:live[m]=nominees[m]
        assert c["kept"]==keep and c["after"]==canon({m:p.state() for m,p in live.items()})

    for region,b in z["held"].items():
        validate("held",region,b,{**live,"fixed_original":known.original,"uncombined_D":known.D},
                 C["held"]["max_relevant"])
        n={r["id"] for r in b["capture"]["ordinary"]}
        for q in b["played"]:
            tag=region+("_ordinary" if q["task"] in n else "_exact_pair");r=q["results"]
            for m in A:paired(held[tag][m],r["fixed_original"],r[m])
            paired(held[tag]["local_vs_fixed"],r[A[0]],r[M])
    assert canon({m:p.state() for m,p in live.items()})==z["final"]
    return counts


def main():
    p=HERE/"run1";n=load(p/"native.json");s=load(p/"start.json")
    assert n["optimizer_steps"]==n["exit"]==0 and n["inputs"]==len(s["pins"])
    for f,h in s["pins"].items():
        with Path(f).open("rb") as b:assert hashlib.file_digest(b,"sha256").hexdigest()==h
    parents=list(origins());assert canon([(r["seed"],r["cycle"]) for r in parents])==s["cohort"]
    totals=Counter();stats={m:Counter() for m in A};cmp={m:Counter() for m in A}
    held=defaultdict(lambda:defaultdict(Counter));records=[]
    for j,(i,k) in enumerate(s["queue"],1):
        seed=C["seed_start"]+10*i+k;z=read(p/"data"/f"{seed}.json.gz")
        assert (seed,i,k)==(z["seed"],z["source_index"],z["replicate"])
        totals.update(review(z,parents[i],stats,cmp,held,records))
        if j%3==0:print(j,"stored real branches reviewed",flush=True)
    assert dict(totals)==n["counts"] and sum(v for k,v in totals.items() if k.endswith("_steps"))==n["steps"]
    o=HERE/"analysis1";o.mkdir()
    q=dict(native=n,roles=stats,nomination_vs_original=cmp,held=held)
    for name,v in (("summary",q),("examples",records)):
        with (o/(name+".json")).open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)
    print(json.dumps(q,indent=2))


if __name__=="__main__":main()
