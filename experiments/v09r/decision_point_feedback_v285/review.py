"""Recount physical traces and replay the decision chain only from stored receipts."""
from collections import Counter, defaultdict
from dataclasses import asdict
from random import Random
import gzip
import json

from study import HERE, REPO, STYLES, cycle, diff, digest, write
from port import Run, Step
from rfl_practice import Boundary, relation
from rfl_decisions import Book, Edit, Policy, Visit, signed


def encode(x):
    return json.loads(json.dumps(x,allow_nan=False))


def unpack(raw):
    return Visit(raw["t"],tuple(raw["x"]),raw["base"],raw["action"])


def rr(e):
    return Run(e["result"],tuple(
        Step(unpack(s["at"]),s["job"],s["made"],s["heat"],s["damaged"],s["missed"],tuple(s["remaining"]))
        for s in e["trace"]))


def policy(x):
    def edit(r):
        return Edit(r["at"],r["prior"],r["replacement"],Boundary(**r["cut"]) if r["cut"] else None,
                    r["side"],r["merit"])
    return Policy(tuple(tuple(map(edit,ls)) for ls in x["layers"]))


def physical(raw, spec):
    """An independent recurrence; no baseline, plant, or execute call."""
    todo = [j[2] for j in spec["jobs"]]
    temperature = spec["initial_heat"]
    okay_due, okay_part = True, True
    for t,s in enumerate(raw["trace"]):
        assert t < 14 and any(todo)
        frame = s["at"]
        pending = [i for i,(release,_,_) in enumerate(spec["jobs"]) if release <= t and todo[i]]
        who = min(pending,key=lambda i:(spec["jobs"][i][1],i)) if pending else -1
        slack = spec["jobs"][who][1]-t if pending else None
        load = sum(todo[i] for i in pending)
        opening = min((j[0]-t for j in spec["jobs"] if j[0]>t),default=15)
        x = [t,temperature,spec["intake"],max(-2,slack) if pending else 0,
             todo[who] if pending else 0,len(pending),load,opening,int(okay_due)+2*int(okay_part)]
        assert frame["x"] == x and frame["t"] == t and s["job"] == who
        base = 0
        if pending:
            until = max(1,slack)
            base = 2
            if (todo[who] >= 2*until or load >= 8) and temperature+spec["intake"] <= 5:
                base = 3
            elif temperature >= 5 and until >= todo[who]:
                base = 1
        a = frame["action"]
        assert base == frame["base"] and 0 <= a < 4
        sink,friction,short = spec["disturbances"][t]
        made = min(todo[who],a-int(short and a==3)) if pending else 0
        if pending:
            todo[who] -= made
        temperature = max(0,temperature+2*a-3-int(sink)+int(made>0 and friction))
        damaged = made>0 and temperature>spec["cutoff"]
        due = not all(todo[i]==0 for i,j in enumerate(spec["jobs"]) if j[1]==t+1)
        assert (s["made"],s["heat"],s["damaged"],s["missed"],s["remaining"]) == (
            made,temperature,damaged,due,todo)
        okay_due &= not due
        okay_part &= not damaged
    assert not any(todo) or len(raw["trace"]) == 14
    assert raw["result"] == int(okay_due and not any(todo))+2*int(okay_part)


class Recorded:
    def __init__(self, events):
        self.q = iter(e for e in events if e["kind"]=="run")

    def execute(self,id,actor,override=None,before=None):
        raw = next(self.q)
        assert id == raw["case"]
        replay = rr(raw)
        for s in replay.trace:
            at = s.at
            a = override[1] if override and at.t==override[0] else actor.action(at.t,at.x,at.base)
            assert a == at.action
            if before:
                before(at)
        return replay


def inspect(z, contract):
    seed = z["seed"]
    arms = contract["arms"]
    tallies = {a:Counter() for a in arms}
    labs = {a:Book(STYLES[a][2]) for a in arms}
    policies = {a:Policy() for a in arms}
    tracked = {}
    examples = []
    assessments = {}
    seen_anchors = {a:set() for a in arms}

    def account(a,e):
        q = tallies[a]
        physical(e,z["worlds"][str(e["case"])])
        n = len(e["trace"])
        q[e["role"]] += 1
        q["steps"] += n
        q["executions"] += 1
        if e["role"] != "held":
            q["learning_steps"] += n
            q["steps_"+e["role"]] += n
        else:
            assert diff(rr(e),policies[a]) is None

    def hold(n):
        by_zone = {}
        for zone,full in z["held"][str(n)].items():
            by_zone[zone] = {}
            for a,rows in full.items():
                assert len(rows) == contract["held_each"] and all(e["role"]=="held" for e in rows)
                for e in rows:
                    account(a,e)
                by_zone[zone][a] = [(e["case"],e["result"]) for e in rows]
            assert len({tuple(i for i,_ in rows) for rows in by_zone[zone].values()})==1
        assessments[n] = by_zone

    hold(0)
    for i,p in enumerate(z["life"]):
        assert p["region"] == contract["regions"][i]
        roots = tuple(range(i*1000,i*1000+contract["ordinary"]))
        panel = tuple(range(i*1000+100,i*1000+100+contract["panel"]))
        for a,h in p["arms"].items():
            replay = Recorded(h["events"])
            report,draft = cycle(replay,roots,panel,labs[a],policies[a],a,Random(seed*65537+i),contract)
            assert next(replay.q,None) is None and encode(report) == h
            q = tallies[a]
            wanted, question, ordinary, trial, result = {},{},{},{},{}
            for e in h["events"]:
                if e["kind"]=="run":
                    account(a,e)
                    key = e["role"],e["case"]
                    assert key not in result
                    result[key] = e
                    if e["role"]=="ordinary":
                        ordinary[e["case"]] = e
                        q["ordinary_both"] += e["result"]==3
                        if a in tracked:
                            earlier, shadow = tracked[a]
                            d = diff(rr(e),shadow)
                            if d is not None and d>=2:
                                q["later_used_late_feedback"] += 1
                                examples.append(dict(kind="reuse",seed=seed,arm=a,round=i,case=e["case"],
                                                     when=d,learned=earlier,result=e["result"]))
                        for k in contract["step_landmarks"]:
                            if q["learning_steps"] <= k:
                                q[f"ordinary_at_{k}"] += 1
                                q[f"ordinary_both_at_{k}"] += e["result"]==3
                    if e["role"] in ("diagnostic","rehearsal"):
                        trial[e["case"]] = e
                elif e["kind"]=="plan":
                    t = e["moment"]
                    assert t < len(ordinary[e["from_case"]]["trace"])
                    assert e["case"] not in ordinary
                    wanted[e["case"]] = t
                elif e["kind"]=="question":
                    id = e["case"]
                    assert e["already_finished"] == list(ordinary)
                    assert id not in question
                    question[id] = e
                    if e["role"] == "rehearsal":
                        assert id not in ordinary and wanted[id]==e["point"]["t"]
                    else:
                        assert id in ordinary and ordinary[id]["result"]!=3
                else:
                    f = e["fact"]
                    id = f["case"]
                    rr0,rr1 = ordinary[id],trial[id]
                    t = f["visit"]["t"]
                    assert e["role"] == question[id]["role"] == rr1["role"]
                    assert f["visit"] == question[id]["point"] and f["other"] == question[id]["other"]
                    assert rr0["trace"][:t] == rr1["trace"][:t]
                    assert f["ordinary"] == rr0["result"] and f["alternative"] == rr1["result"]
                    x0,x1 = rr0["trace"][t]["at"],rr1["trace"][t]["at"]
                    assert x0 == f["visit"] and x0["x"]==x1["x"] and x1["action"]==f["other"]!=x0["action"]
                    assert not STYLES[a][0] or t<2
                    q["pairs"] += 1
                    q["late_pairs"] += t>=2
                    q["t"+str(t)] += 1
                    seen_anchors[a].add((t,x0["action"],f["other"]))
                    k = relation(f["ordinary"],f["alternative"])
                    q["branch_gain"] += k==1
                    q["branch_harm"] += k==-1
                    q["branch_tradeoff"] += k==2
                    q["late_branch_gain"] += t>=2 and k==1
                    if e["role"]=="rehearsal":
                        nonpositive = question[id]["forecast"][1]<=0
                        q["rehearsed_nonpositive"] += nonpositive
                        q["nonpositive_real_gain"] += nonpositive and k==1
                    if e["before"] != e["after"]:
                        q["new_scope" if e["before"] is None else ("withdrawn_scope" if e["after"] is None else "changed_scope")] += 1
                        examples.append(dict(kind="partition",seed=seed,arm=a,round=i,evidence=e))
            assert tuple(ordinary)==roots and len(question)==len(trial)<=contract["practice"]
            assert sum(x["role"]=="rehearsal" for x in question.values())<=contract["prospective"]
            q["preplanned_unreached"] += sum(question.get(x,{}).get("role")!="rehearsal" for x in wanted)
            assert len(h["panel"]) == contract["panel"]
            q["whole_draft"] += draft!=policies[a]
            q["with_actual_action_difference"] += any(row["when"] is not None for row in h["panel"])
            q["veto_loss"] += h["losses"]>0
            q["gains_and_losses"] += h["gains"]>0 and h["losses"]>0
            gains = losses = 0
            proof = []
            for row,id in zip(h["panel"],panel):
                assert row["case"] == id
                r = result["validation_current",id]
                t = result.get(("validation_proposal",id))
                assert row["c"] == r["result"]
                if t is None:
                    assert draft == policies[a]
                    continue
                assert row["t"] == t["result"]
                common = next((j for j,(u,v) in enumerate(zip(r["trace"],t["trace"]))
                               if u["at"]["action"]!=v["at"]["action"]),None)
                assert row["when"]==common
                if common is None:
                    assert t["trace"] == r["trace"]
                else:
                    assert r["trace"][:common] == t["trace"][:common]
                    assert r["trace"][common]["at"]["x"] == t["trace"][common]["at"]["x"]
                    q["omits_late_action"] += row["omit_late"] is not None
                    q["omits_partition_action"] += row["omit_partition"] is not None
                repair = relation(row["c"],row["t"])==1
                gains += repair
                losses += bool(row["c"]&~row["t"])
                if h["kept"] and repair:
                    late = common>=2 and row["omit_late"]==common
                    split = row["omit_partition"]==common
                    q["kept_late_gain_site"] += late
                    q["kept_new_partition_gain_site"] += split
                    if late or split:
                        proof.append(row)
            assert gains==h["gains"] and losses==h["losses"] and h["kept"]==bool(gains and not losses)
            q["confirmation_gains"] += gains
            q["confirmation_losses"] += losses
            q["kept"] += h["kept"]
            if h["kept"]:
                policies[a] = draft
                if proof:
                    examples.append(dict(kind="kept",seed=seed,arm=a,round=i,rows=proof,
                                         controls=len(panel),lost=losses))
                    if any(row["when"]>=2 and row["when"]==row["omit_late"] for row in proof):
                        tracked[a] = (i,policy(h["without_late"]))
                        q["kept_because_late_evidence_action"] += 1
                    else:
                        tracked.pop(a,None)
                else:
                    tracked.pop(a,None)
        if i+1 in contract["held_rounds"]:
            hold(i+1)
    for a in arms:
        q = tallies[a]
        assert encode(asdict(policies[a]))==z["final"][a]
        assert all(q[k]==n for k,n in z["totals"][a].items())
        q["distinct_tested_time_action_pair"] += len(seen_anchors[a])
        for rows in labs[a].facts.values():
            q["opposed_pair"] += len({signed(r.ordinary,r.alternative) for r in rows}&{-1,1}) == 2
            at = defaultdict(set)
            for r in rows:
                at[r.visit.t].add(signed(r.ordinary,r.alternative))
            q["same_time_opposed_pair_cells"] += sum({-1,1}<=dr for dr in at.values())
    return dict(seed=seed,tallies=tallies,held=assessments,examples=examples)


def main():
    out = HERE/"analysis1"
    out.mkdir()
    start = json.loads((HERE/"run1/start.json").read_bytes())
    native = json.loads((HERE/"run1/exit.json").read_bytes())
    assert native["code"]==0 and native["parameter_updates"]==0
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    c = start["contract"]
    d = HERE/"run1/data"
    assert {p.name for p in d.glob("*.json.gz")}=={f"{seed}.json.gz" for seed in c["seeds"]}
    all_lives = []
    totals = {a:Counter() for a in c["arms"]}
    for seed in c["seeds"]:
        with gzip.open(d/f"{seed}.json.gz","rt",encoding="utf8") as f:
            stored = json.load(f)
        assert stored["seed"]==seed
        report = inspect(stored,c)
        all_lives.append(report)
        for a,v in report["tallies"].items():
            totals[a].update(v)
    assert all(totals[a][k]==n for a,v in native["totals"].items() for k,n in v.items())
    write(out/"report.json",dict(verified=native,totals=totals,lives=all_lives))
    print(json.dumps(totals,indent=2))


if __name__ == "__main__":
    main()
