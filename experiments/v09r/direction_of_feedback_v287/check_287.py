"""Independent raw and likelihood checks; no environment calls during readback."""
from collections import Counter, defaultdict
from dataclasses import asdict
from math import log,isclose
from random import Random
import gzip
import json

from run_287 import HERE,REPO,MODES,digest,run_block,write,first_difference
from audit_286 import Recorded,physical,rr,policy,encode,on_first,branch,label,probs
from rfl_directional import Ledger
from rfl_decisions import Policy

GAIN,HARM,SAME,TRADE=range(4)


def status(data,direction):
    if not all(data["counts"]) or (direction and not any(data["directions"])):
        return "pending"
    return "supported" if data["direction" if direction else "joint"]>0 else "rejected"


def receipt_record(theory):
    return dict(
        **{k:sum(r[k] for r in theory["records"]) for k in ("joint","direction","occurrence")},
        counts=[sum(r["side"]==j for r in theory["records"]) for j in (0,1)],
        directions=[sum(r["side"]==j and r["result"]!=SAME for r in theory["records"]) for j in (0,1)]
    )


def check_life(life,c):
    seed=life["seed"]
    modes=c["arms"]
    active={a:Policy() for a in modes}
    notebooks={a:{} for a in modes}
    prior={a:defaultdict(lambda:(defaultdict(list),{})) for a in modes}
    sums={a:Counter() for a in modes}
    proof=[]
    held={}
    installed={}

    def count(a,e):
        physical(e,life["worlds"][str(e["case"])])
        n=len(e["trace"])
        sums[a][e["role"]]+=1
        sums[a]["steps"]+=n
        sums[a]["executions"]+=1
        return n

    def check_held(k):
        stage={}
        for region,bank in life["held"][str(k)].items():
            stage[region]={}
            ids=set()
            for a,receipts in bank.items():
                assert len(receipts)==c["held_each"]
                ids.add(tuple(e["case"] for e in receipts))
                for e in receipts:
                    assert e["role"]=="held" and on_first(e,active[a]) is None
                    count(a,e)
                stage[region][a]=[(e["case"],e["result"]) for e in receipts]
            assert len(ids)==1
        held[k]=stage

    check_held(0)
    for i,stage in enumerate(life["history"]):
        assert stage["region"]==c["regions"][i]
        n=c["discovery_ordinary"]+c["ordinary_per_batch"]*c["batches"]
        roots=tuple(range(1000*i,1000*i+n))
        panel=tuple(range(1000*i+100,1000*i+100+c["panel"]))
        for a,h in stage["arms"].items():
            who=active[a]
            only=MODES[a][0]
            if who not in notebooks[a]:
                notebooks[a][who]=Ledger(only)
            archive=Recorded(h["events"])
            rebuilt,whole=run_block(archive,roots,panel,who,notebooks[a][who],a,Random(seed*65537+i),c)
            assert not archive.order and encode(rebuilt)==h
            q=sums[a]
            factual,models=prior[a][who]
            ordinary,executed,asked,paused={},{},{},{}
            focus=None
            for e in h["events"]:
                k=e["kind"]
                if k=="run":
                    role,id=e["role"],e["case"]
                    assert (role,id) not in executed
                    executed[role,id]=e
                    cost=count(a,e)
                    if role=="ordinary":
                        spent=paused.get(id,{}).get("paid",0)
                        cost-=spent
                        if id in paused:
                            expected=e["trace"][spent]["at"] if spent<len(e["trace"]) else None
                            assert spent<=len(e["trace"]) and expected==paused[id]["visit"]
                        ordinary[id]=e
                        q["steps_learning"]+=cost
                        q["both_ordinary"]+=e["result"]==3
                        for target in c["step_landmarks"]:
                            if q["steps_learning"]<=target:
                                q[f"ordinary_{target}"]+=1
                                q[f"both_{target}"]+=e["result"]==3
                        if a in installed:
                            at,old,flat=installed[a]
                            uses,avoids=on_first(e,old),on_first(e,flat)
                            q["later_applied"]+=uses is not None
                            q["later_refrained"]+=avoids is not None
                            if uses is not None or avoids is not None:
                                proof.append(dict(kind="reuse",arm=a,seed=seed,block=i,learned=at,
                                                  case=id,applied=uses,refrained=avoids,actual=e["result"]))
                    else:
                        q["steps_learning"]+=cost
                elif k=="focus":
                    focus=tuple(e["cell"])
                elif k=="prefix_bank":
                    assert tuple(e["cell"])==focus
                    for s in e["prefixes"]:
                        assert s["case"] not in paused and s["case"] not in ordinary
                        assert s["paid"]<=focus[0]
                        if s["visit"] is not None:
                            assert s["paid"]==s["visit"]["t"]==focus[0]
                        paused[s["case"]]=s
                        q["steps_learning"]+=s["paid"]
                        q["prefix_steps"]+=s["paid"]
                elif k=="hypothesis":
                    key=tuple(e["cell"])
                    ident=key,e["version"]
                    x=e["idea"]
                    assert ident not in models
                    facts=factual[key]
                    assert x["born"]==[s["case"] for s in facts]
                    assert x["flat"]==probs(facts)
                    left,right=([f for f in facts if branch(x["gate"],f["visit"]["x"])==j] for j in (0,1))
                    assert x["split"]==[probs(left),probs(right)]
                    models[ident]=dict(idea=x,records=[],state="pending",block=i)
                    q["nominated"]+=1
                elif k=="ask":
                    id=e["case"]
                    assert id not in asked
                    asked[id]=e
                    v=e["visit"]
                    key=v["t"],v["action"],e["other"]
                    if e["role"]=="rehearsal":
                        assert id not in ordinary and paused[id]["visit"]==v and key==focus
                    else:
                        assert id in ordinary and ordinary[id]["result"]!=3 and e["prediction"] is None
                    pred=e["prediction"]
                    if pred:
                        w=models[key,pred["version"]]["idea"]
                        side=branch(w["gate"],v["x"])
                        assert id not in w["born"]
                        assert (side,w["flat"],w["split"][side])==(pred["side"],pred["flat"],pred["split"])
                else:
                    assert k=="answer"
                    f=e["data"]
                    id=f["case"]
                    ask=asked[id]
                    before=ordinary[id]
                    after=executed[e["role"],id]
                    v=f["visit"]
                    t=v["t"]
                    assert ask["role"]==after["role"] and ask["visit"]==v and ask["other"]==f["other"]
                    assert before["trace"][t]["at"]==v and after["trace"][t]["at"]["x"]==v["x"]
                    assert before["trace"][:t]==after["trace"][:t]
                    assert after["trace"][t]["at"]["action"]==f["other"]!=v["action"]
                    assert (before["result"],after["result"])==(f["ordinary"],f["alternative"])
                    true=label(before["result"],after["result"])
                    assert true==e["category"]
                    key=t,v["action"],f["other"]
                    factual[key].append(f)
                    q["pairs"]+=1
                    q["local_gain"]+=true==GAIN
                    q["local_lost"]+=true in (HARM,TRADE)
                    forecast=ask["prediction"]
                    if forecast:
                        record=e["likelihood"]
                        p,d=forecast["flat"],forecast["split"]
                        w0,w1=1-p[SAME],1-d[SAME]
                        total=log(d[true]/p[true])
                        if true==SAME:
                            occurrence,direction=total,0.
                        else:
                            occurrence=log(w1/w0)
                            direction=log((d[true]/w1)/(p[true]/w0))
                        assert record==dict(case=id,side=forecast["side"],result=true,
                                            joint=total,occurrence=occurrence,direction=direction)
                        assert isclose(occurrence+direction,total,rel_tol=1e-12,abs_tol=2e-15)
                        tr=models[key,forecast["version"]]
                        tr["records"].append(record)
                        summary=receipt_record(tr)
                        after_state=status(summary,only)
                        assert after_state==e["version_state"]
                        q["support_reversed"] += tr["state"]=="supported" and after_state!="supported"
                        tr["state"]=after_state
                        q["predictions"]+=1
                        q["changed_feedback"]+=true!=SAME
                        q["log_joint"]+=total
                        q["log_occurrence"]+=occurrence
                        q["log_direction"]+=direction
                    else:
                        assert e["likelihood"] is None and e["version_state"] is None
            assert tuple(ordinary)==roots
            assert sum(s=="diagnostic" for s,_ in executed)<=c["diagnostic_limit"]
            assert sum(s=="rehearsal" for s,_ in executed)<=c["batches"]*c["practice_per_batch"]
            assert len(asked)==sum(s in ("diagnostic","rehearsal") for s,_ in executed)

            why=h["reasons"]
            sc=h["draft"]
            if why is not None:
                tr=models[tuple(sc["cell"]),sc["theory"]]
                assert why==receipt_record(tr)
                assert status(why,only)=="supported"
                q["scoped"]+=1
                q["scope_joint_nonpositive"]+=why["joint"]<=0
                q["scope_direction_nonpositive"]+=why["direction"]<=0
                q["scope_no_observed_change"]+=not any(why["directions"])
            gain=lost=helped=harmed=actions=0
            for r,id in zip(h["panel"],panel,strict=True):
                assert r["case"]==id
                old=executed["whole_current",id]
                new=executed.get(("whole_proposed",id))
                flat=executed.get(("whole_ungated",id))
                assert (old["result"],new["result"] if new else None,flat["result"] if flat else None)==(
                    r["current"],r["proposed"],r["ungated"])
                for a0,b0,k0 in ((old,new,"first"),(new,flat,"scope_changes")):
                    if b0 is not None:
                        t=first_difference(rr(a0),rr(b0))
                        assert t==r[k0]
                        if t is None:
                            assert a0["trace"]==b0["trace"]
                        else:
                            assert a0["trace"][:t]==b0["trace"][:t]
                            assert a0["trace"][t]["at"]["x"]==b0["trace"][t]["at"]["x"]
                    else:
                        assert r[k0] is None
                if new is not None:
                    gain+=label(old["result"],new["result"])==GAIN
                    lost+=bool(old["result"]&~new["result"])
                if flat is not None:
                    helped+=label(flat["result"],new["result"])==GAIN
                    harmed+=bool(flat["result"]&~new["result"])
                    actions+=r["scope_changes"] is not None
            assert (gain,lost,bool(gain and not lost))==(h["gains"],h["losses"],h["kept"])
            q["kept"]+=h["kept"]
            q["whole_gain"]+=gain
            q["whole_loss"]+=lost
            q["scope_real_actions"]+=actions
            q["scope_help"]+=helped
            q["scope_harm"]+=harmed
            if why is not None:
                q["scoped_kept"]+=h["kept"]
                proof.append(dict(kind="scope",arm=a,seed=seed,block=i,key=sc["cell"],gate=sc["full"]["layers"][-1],
                          prediction_birth=encode(tr),reasons=why,kept=h["kept"],gain=gain,loss=lost,
                          scope_help=helped,scope_harm=harmed,panel=h["panel"]))
            if h["kept"]:
                active[a]=whole
                if why is None:
                    installed.pop(a,None)
                else:
                    installed[a]=(i,who,policy(sc["ungated"]))
        if i+1 in c["held_rounds"]:
            check_held(i+1)
    for a in modes:
        q=sums[a]
        assert all(q[k]==n for k,n in life["totals"][a].items())
        assert encode(asdict(active[a]))==life["final"][a]
        assert q["steps_learning"]==sum(
            len(e["trace"]) for v in life["history"] for e in v["arms"][a]["events"] if e["kind"]=="run")
        for _,scope in prior[a].values():
            for tr in scope.values():
                q["ended_"+tr["state"]]+=1
                if tr["state"]=="supported":
                    r=receipt_record(tr)
                    q["supported_nonpositive_direction"]+=r["direction"]<=0
                    q["supported_nonpositive_joint"]+=r["joint"]<=0
        assert q["nominated"]==sum(q["ended_"+s] for s in ("supported","rejected","pending"))
    return dict(seed=seed,metrics=sums,held=held,witnesses=proof)


def main():
    out=HERE/"analysis1"
    out.mkdir()
    native=HERE/"run1"
    start=json.loads((native/"start.json").read_bytes())
    end=json.loads((native/"exit.json").read_bytes())
    assert end["code"]==0 and end["parameter_updates"]==0
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    c=start["contract"]
    assert {p.name for p in (native/"data").glob("*.json.gz")}=={f"{k}.json.gz" for k in c["seeds"]}
    reports=[]
    totals={a:Counter() for a in c["arms"]}
    for seed in c["seeds"]:
        with gzip.open(native/"data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        assert z["seed"]==seed
        report=check_life(z,c)
        reports.append(report)
        for a,q in report["metrics"].items():
            totals[a].update(q)
    assert all(totals[a][k]==n for a,q in end["totals"].items() for k,n in q.items())
    write(out/"summary.json",dict(native=end,totals=totals,lives=reports))
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    main()
