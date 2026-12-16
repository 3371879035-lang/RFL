"""Raw trajectories and pre-outcome receipts, read back without simulator calls."""
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from math import log
from random import Random
import gzip
import json

from run_286 import HERE,REPO,block,digest,first_difference,write
from rfl_hypotheses import Notebook, GAIN,HARM,SAME,TRADE
from rfl_decisions import Policy
from review import physical,rr,policy,encode


class RecordedSession:
    def __init__(self,raw,queue,actor,override):
        self.raw,self.queue = raw,queue
        self.answer = rr(raw)
        for step in self.answer.trace:
            p = step.at
            a = override[1] if override is not None and override[0]==p.t else actor.action(p.t,p.x,p.base)
            assert a==p.action

    def pause(self,t):
        trace = self.answer.trace
        return min(t,len(trace)),trace[t].at if t<len(trace) else None

    def finish(self):
        assert self.queue.popleft() is self.raw
        return self.answer


class Recorded:
    def __init__(self,events):
        self.order = deque(e for e in events if e["kind"]=="run")
        self.by_root = defaultdict(deque)
        for r in self.order:
            self.by_root[r["case"]].append(r)

    def session(self,id,current,override=None):
        return RecordedSession(self.by_root[id].popleft(),self.order,current,override)


def label(old,new):
    if old==new:
        return SAME
    missing,extra = old&~new,new&~old
    return TRADE if missing and extra else (HARM if missing else GAIN)


def probs(rows):
    c = Counter(label(f["ordinary"],f["alternative"]) for f in rows)
    return [(c[i]+.5)/(len(rows)+2) for i in range(4)]


def branch(g,x):
    return int(2*x[g["axis"]]>g["twice"])


def on_first(e,compared):
    return next((s.at.t for s in rr(e).trace if compared.action(s.at.t,s.at.x,s.at.base)!=s.at.action),None)


def inspect(z,contract):
    seed = z["seed"]
    arms = contract["arms"]
    active = {a:Policy() for a in arms}
    models = {a:{} for a in arms}
    declared = {a:defaultdict(lambda:[defaultdict(list),{}]) for a in arms}
    totals = {a:Counter() for a in arms}
    assessment, cases, retained = {},[],{}

    def count(a,e):
        physical(e,z["worlds"][str(e["case"])])
        q = totals[a]
        q["steps"] += len(e["trace"])
        q["executions"] += 1
        q[e["role"]] += 1

    def hold(k):
        assessment[k] = {}
        for region,group in z["held"][str(k)].items():
            assessment[k][region] = {}
            assert set(group)==set(arms)
            shared = set()
            for a,rows in group.items():
                assert len(rows)==contract["held_each"]
                for e in rows:
                    assert e["role"]=="held" and on_first(e,active[a]) is None
                    count(a,e)
                shared.add(tuple(e["case"] for e in rows))
                assessment[k][region][a] = [(e["case"],e["result"]) for e in rows]
            assert len(shared)==1

    hold(0)
    for i,stage in enumerate(z["history"]):
        assert stage["region"]==contract["regions"][i]
        assert set(stage["arms"])==set(arms)
        limit = contract["discovery_ordinary"]+contract["ordinary_per_batch"]*contract["batches"]
        roots = tuple(range(i*1000,i*1000+limit))
        panel = tuple(range(i*1000+100,i*1000+100+contract["panel"]))
        for a,h in stage["arms"].items():
            cur = active[a]
            if cur not in models[a]:
                models[a][cur]=Notebook()
            arena = Recorded(h["events"])
            rebuilt,proposed = block(arena,roots,panel,cur,models[a][cur],a,Random(seed*65537+i),contract)
            assert not arena.order and encode(rebuilt)==h
            facts,theories = declared[a][cur]
            total = totals[a]
            current_bank = None
            chosen_repeat = None
            ordinary,variants,advance,asked,played = {},{},{},{},{}
            touched = set()

            for e in h["events"]:
                k=e["kind"]
                if k=="run":
                    count(a,e)
                    role,id=e["role"],e["case"]
                    assert (role,id) not in played
                    played[role,id]=e
                    full = len(e["trace"])
                    already = advance.get(id,{}).get("paid",0) if role=="ordinary" else 0
                    total["learning_steps"] += full-already
                    total["steps_"+role] += full
                    if role=="ordinary":
                        ordinary[id]=e
                        if id in advance:
                            before = advance[id]
                            assert before["visit"]==(
                                e["trace"][before["paid"]]["at"] if before["paid"]<full else None)
                            assert before["paid"]<=full
                        total["ordinary_both"] += e["result"]==3
                        for target in contract["step_landmarks"]:
                            if total["learning_steps"]<=target:
                                total[f"complete_{target}"] += 1
                                total[f"both_{target}"] += e["result"]==3
                        if a in retained:
                            learned,old,flat = retained[a]
                            used,abstained = on_first(e,old),on_first(e,flat)
                            total["later_applied_scope"] += used is not None
                            total["later_scope_refrained"] += abstained is not None
                            if used is not None or abstained is not None:
                                cases.append(dict(kind="reuse",arm=a,seed=seed,block=i,learned=learned,
                                                  case=id,applied_at=used,refrained_at=abstained,result=e["result"]))
                    if role in ("diagnostic","rehearsal"):
                        assert id in ordinary and id in asked
                        variants[id]=e
                elif k=="focus":
                    chosen_repeat = tuple(e["cell"])
                elif k=="prefix_bank":
                    current_bank = tuple(e["cell"])
                    assert a=="breadth" or chosen_repeat==current_bank
                    assert len(e["prefixes"])==contract["ordinary_per_batch"]
                    for r in e["prefixes"]:
                        assert r["case"] not in advance and r["case"] not in ordinary
                        assert r["paid"]<=current_bank[0]
                        if r["visit"] is not None:
                            assert r["visit"]["t"]==current_bank[0]==r["paid"]
                        advance[r["case"]]=r
                        total["learning_steps"]+=r["paid"]
                        total["paused_prefix_steps"]+=r["paid"]
                        total["rehearsal_eligible"] += (r["visit"] is not None and r["visit"]["action"]==current_bank[1])
                elif k=="hypothesis":
                    key=tuple(e["cell"])
                    ident=(key,e["version"])
                    idea=e["idea"]
                    assert ident not in theories
                    sources=facts[key]
                    assert idea["born"]==[f["case"] for f in sources]
                    assert idea["flat"]==probs(sources)
                    g=idea["gate"]
                    gs=[[f for f in sources if branch(g,f["visit"]["x"])==side] for side in (0,1)]
                    assert idea["split"]==list(map(probs,gs))
                    directions=[sum(int(label(f["ordinary"],f["alternative"])==GAIN)
                                   -int(label(f["ordinary"],f["alternative"]) in (HARM,TRADE)) for f in s) for s in gs]
                    assert directions[0]*directions[1]<0
                    theories[ident]=dict(idea=idea,ts=[0,0],value=0.,state="pending",birth=i,used=[])
                    total["nominations"]+=1
                elif k=="ask":
                    id=e["case"]
                    assert id not in asked
                    asked[id]=e
                    v=e["visit"]
                    key=(v["t"],v["action"],e["other"])
                    if e["role"]=="rehearsal":
                        assert id not in ordinary and advance[id]["visit"]==v and key==current_bank
                    else:
                        assert id in ordinary and ordinary[id]["result"]!=3 and e["prediction"] is None
                    if e["prediction"] is not None:
                        p=e["prediction"]
                        s=theories[key,p["version"]]
                        assert id not in s["idea"]["born"]
                        b=branch(s["idea"]["gate"],v["x"])
                        assert (b,s["idea"]["flat"],s["idea"]["split"][b])==(p["side"],p["flat"],p["split"])
                else:
                    assert k=="answer"
                    f=e["data"]
                    id=f["case"]
                    p=asked[id]
                    v,t=p["visit"],p["visit"]["t"]
                    primary,aux=ordinary[id],variants[id]
                    assert p["role"]==e["role"]==aux["role"]
                    assert primary["trace"][:t]==aux["trace"][:t] and primary["trace"][t]["at"]==v
                    assert aux["trace"][t]["at"]["x"]==v["x"] and aux["trace"][t]["at"]["action"]==p["other"]!=v["action"]
                    assert f==dict(case=id,visit=v,other=p["other"],ordinary=primary["result"],alternative=aux["result"])
                    key=(t,v["action"],p["other"])
                    facts[key].append(f)
                    touched.add(key)
                    score=label(f["ordinary"],f["alternative"])
                    assert score==e["category"]
                    total["comparisons"] += 1
                    total["gain_in_practice"] += score==GAIN
                    total["alternative_loses_a_requirement"] += score in (HARM,TRADE)
                    if p["prediction"] is not None:
                        y=p["prediction"]
                        st=theories[key,y["version"]]
                        delta=log(y["split"][score]/y["flat"][score])
                        assert e["score_increment"]==delta
                        st["ts"][y["side"]]+=1
                        st["used"].append((id,y["side"],score,delta))
                        st["value"]=sum(a[-1] for a in st["used"])
                        state = "pending" if not all(st["ts"]) else ("supported" if st["value"]>0 else "rejected")
                        assert (state,st["value"])==(e["version_state"],e["version_score"])
                        if state!=st["state"] and state!="pending":
                            total["entered_"+state]+=1
                            if st["state"]=="supported":
                                total["lost_previous_support"]+=1
                        st["state"]=state
                        total["prediction_comparisons"]+=1
                        total["predictive_log_gain"]+=delta
                    else:
                        assert e["score_increment"] is None

            assert tuple(ordinary)==roots and len(asked)==len(variants)
            assert sum(e["role"]=="diagnostic" for e in asked.values())<=contract["diagnostic_limit"]
            assert sum(e["role"]=="rehearsal" for e in asked.values())<=contract["batches"]*contract["practice_per_batch"]
            total["distinct_in_block"]+=len(touched)
            sc=h["draft"]
            if sc["theory"] is not None:
                cc=tuple(sc["cell"])
                st=theories[cc,sc["theory"]]
                assert st["state"]=="supported" and st["value"]>0 and all(st["ts"])
                total["scoped_full_trials"]+=1
            gains=losses=0
            helps_scope=hurts_scope=0
            for row,id in zip(h["panel"],panel,strict=True):
                assert row["case"]==id
                left=played["whole_current",id]
                right=played.get(("whole_proposed",id))
                flat=played.get(("whole_ungated",id))
                assert row["current"]==left["result"]
                assert row["proposed"]==(right["result"] if right else None)
                assert row["ungated"]==(flat["result"] if flat else None)
                if right is not None:
                    split=first_difference(rr(left),rr(right))
                    assert split==row["first"]
                    if split is None:
                        assert left["trace"]==right["trace"]
                    else:
                        assert left["trace"][:split]==right["trace"][:split]
                        assert left["trace"][split]["at"]["x"]==right["trace"][split]["at"]["x"]
                    gains+=label(left["result"],right["result"])==GAIN
                    losses+=bool(left["result"]&~right["result"])
                if flat is not None:
                    split=first_difference(rr(right),rr(flat))
                    assert split==row["scope_changes"]
                    if split is None:
                        assert right["trace"]==flat["trace"]
                    else:
                        assert right["trace"][:split]==flat["trace"][:split]
                        assert right["trace"][split]["at"]["x"]==flat["trace"][split]["at"]["x"]
                        total["gate_changed_a_real_action"]+=1
                    helps_scope+=label(flat["result"],right["result"])==GAIN
                    hurts_scope+=bool(flat["result"]&~right["result"])
            assert (gains,losses,bool(gains and not losses))==(h["gains"],h["losses"],h["kept"])
            total["gains_in_whole_trial"]+=gains
            total["losses_in_whole_trial"]+=losses
            total["scope_helped_vs_actual_ungated"]+=helps_scope
            total["scope_hurt_vs_actual_ungated"]+=hurts_scope
            total["kept"]+=h["kept"]
            if sc["theory"] is not None:
                assert (sc["ungated"] is not None)
                cases.append(dict(kind="scope",seed=seed,arm=a,block=i,key=cc,version=sc["theory"],
                                  evidence=encode(st),kept=h["kept"],gains=gains,losses=losses,
                                  affects=helps_scope,harms=hurts_scope,panel=h["panel"]))
                total["scoped_kept"]+=h["kept"]
                if h["kept"]:
                    retained[a]=(i,cur,policy(sc["ungated"]))
            elif h["kept"]:
                retained.pop(a,None)
            if h["kept"]:
                active[a]=proposed
        if i+1 in contract["held_rounds"]:
            hold(i+1)
    for a in arms:
        q=totals[a]
        assert q["learning_steps"]==q["steps"]-sum(len(e["trace"]) for b in z["held"].values()
                                    for group in b.values() for e in group[a])
        assert all(q[k]==n for k,n in z["totals"][a].items())
        assert encode(asdict(active[a]))==z["final"][a]
        for facts,theories in declared[a].values():
            for key,rows in facts.items():
                q["distinct_incumbent_site"]+=1
                q["singletons"]+=len(rows)==1
                labels={label(f["ordinary"],f["alternative"]) for f in rows}
                q["same_site_conflict"]+=GAIN in labels and bool(labels & {HARM,TRADE})
            for st in theories.values():
                q["ended_"+st["state"]]+=1
        assert q["nominations"]==sum(q["ended_"+s] for s in ("supported","rejected","pending"))
    return dict(seed=seed,metrics=totals,held=assessment,examples=cases)


def main():
    out=HERE/"analysis2"
    out.mkdir()
    run=HERE/"run1"
    start=json.loads((run/"start.json").read_bytes())
    status=json.loads((run/"exit.json").read_bytes())
    assert status["code"]==0 and status["parameter_updates"]==0
    assert all(digest(REPO/f)==sha for f,sha in start["inputs"].items())
    c=start["contract"]
    paths=run/"data"
    assert {p.name for p in paths.glob("*.json.gz")}=={f"{seed}.json.gz" for seed in c["seeds"]}
    all_results=[]
    counts={a:Counter() for a in c["arms"]}
    for seed in c["seeds"]:
        with gzip.open(paths/f"{seed}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        assert seed==z["seed"]
        got=inspect(z,c)
        all_results.append(got)
        for a,n in got["metrics"].items():
            counts[a].update(n)
    assert all(counts[a][k]==n for a,q in status["totals"].items() for k,n in q.items())
    write(out/"summary.json",dict(native=status,counts=counts,lives=all_results))
    print(json.dumps(counts,indent=2))


if __name__=="__main__":
    main()
