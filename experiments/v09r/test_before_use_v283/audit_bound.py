"""Verify chronology, physical pairs, ignorance before precommit, and whether new receipts reached action."""
from collections import Counter, defaultdict
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
import json

from study_rehearsal import C, H, HERE, V282, K,P,R,F,ARMS,FAILURE,RANDOM,ACTIVE,program,tally
from observed_law import code, relation
canon = K.canon

spec = spec_from_file_location("v279_physical_truth_for_283",R.V279/"audit.py")
T = module_from_spec(spec)
spec.loader.exec_module(T)


def effects(counter, base, new, label):
    d = K.delta(base["req"],new["req"])
    counter.update({label+"_pairs":1,label+"_fix":1 in d and -1 not in d,label+"_harm":-1 in d,
                    label+"_equal":not any(d), label+"_mixed":1 in d and -1 in d})
    return d


def check_practice(block, m, roots, live, lab, memory, time, rng, stats, used_for_later, cost):
    p = block["practice"]
    allroots = {q["id"]:q for q in roots}
    assert set(allroots)==set(p["ordinary"])
    only = deepcopy(lab) if any(q["kind"]=="precommit" for q in p["questions"]) else None
    completed, used = {},set()
    events, q_iter = iter(p["journal"]),iter(p["questions"])
    n_questions = 0
    new_facts = []
    cost["practice"] += sum(r["steps"] for r in roots)

    def ordinary(raw, standalone):
        key = raw["id"]
        if standalone:
            assert next(events)==["ordinary",key]
        assert key not in completed
        value = p["ordinary"][key]
        T.check(raw,value,live)
        if raw["point"] is not None and live.id in used_for_later and live.at(raw["point"])!=live.parent.at(raw["point"]):
            stats["later_ordinary_use_of_kept_revision"]+=1
        completed[key] = value
        point = raw["point"]
        public = point["public"] if point else None
        memory.observe(point,value)
        for b in (lab,only):
            if b is not None:
                b.archive_ordinary(public,value,f"ordinary/{key}")
        cost["practice"] += value["steps"]
        stats.update(ordinary=1,ordinary_success=all(value["req"]),ordinary_checkpoint=point is not None)

    def question(kind, raw, us, them, by, pred, opts, chosen, meta):
        nonlocal n_questions
        key = raw["id"]
        assert next(events)==[kind,key]
        saved = next(q_iter)
        assert (key,kind,opts,chosen,canon(by))==(saved["task"],saved["kind"],saved["options"],saved["choice"],saved["how"])
        assert (canon(pred),canon(meta))==(saved["forecast"],saved["estimate"])
        assert key not in used
        T.check(raw,saved["alternate"],live,them)
        opts_req = completed[key]["req"],saved["alternate"]["req"]
        k,v = map(code,opts_req)
        point = raw["point"]["atoms"]
        fid = f"{kind}/{key}"
        fact, opened = lab.observe(fid,time,point,us,them,opts_req,pred,"practice")
        assert (canon(fact),canon(opened))==(saved["fact"],saved["opened"])
        if only is not None and kind=="diagnostic":
            other = only.forecast(point,us,them,H-raw["at"])
            only.observe(fid,time,point,us,them,opts_req,other,"practice")
        for target in (lab,only):
            if target is not None:
                target.archive_ordinary(raw["point"]["public"], saved["alternate"],fid)
        n_questions+=1
        used.add(key)
        cat=relation(k,v)
        stats.update(questions=1,question_fix=cat==2,question_harm=cat in (0,3))
        cost["practice"]+=saved["alternate"]["steps"]
        if kind=="precommit":
            untested_both=k==3 and meta["completed_current_both"]==0
            stats.update(precommit=1,precommit_nonpositive=meta["present_advantage"]<=0,
                         precommit_current_both=k==3,precommit_first_current_both=untested_both,
                         precommit_both_preserved=k==3 and v==3,precommit_both_lost=k==3 and v!=3,
                         precommit_fix=cat==2,precommit_harm=cat in (0,3),
                         precommit_nonpositive_fix=meta["present_advantage"]<=0 and cat==2,
                         precommit_opens=opened is not None)
            new_facts.append(dict(id=fid,known_current_before=meta["known_regular_outcomes"],
                                 exact_pair=canon((us,them)),actual=[*opts_req],
                                 actual_contrast=canon(opened),prediction=meta["present_advantage"],
                                 earlier_both=meta["completed_current_both"],came_from_missing=untested_both))

    def diagnosed():
        revealed = [(x,None) for x in roots if x["id"] in completed]
        chosen = R.nominate(lab,R.CONDITIONED,revealed,completed,used,rng)
        if chosen is None:
            return False
        (raw,_,a,b,by),f,n,j,meta = chosen
        assert not all(completed[raw["id"]]["req"])
        question("diagnostic",raw,a,b,by,f,n,j,meta)
        return True

    for raw in roots[:C["early"]]:
        ordinary(raw,True)
    for _ in range(C["early_diagnostic"]):
        if not diagnosed():
            break
    if m!=FAILURE:
        for _ in range(C["prospective_cap"]):
            if n_questions==C["questions"]:
                break
            fresh = [(r,None) for r in roots[C["early"]:] if r["id"] not in completed]
            guess = F.nominate(lab,memory,live,fresh,m==ACTIVE,rng,H)
            if guess is None:
                break
            (raw,_,plan), j,n,meta = guess
            a,b = plan["a"],plan["b"]
            pred = lab.forecast(raw["point"]["atoms"],a,b,H-raw["at"])
            meta["known_regular_outcomes"] = tuple(completed)
            assert raw["id"] not in completed
            ordinary(raw,False)
            question("precommit",raw,a,b,plan["support"],pred,n,j,meta)
    for raw in roots[C["early"]:]:
        if raw["id"] not in completed:
            ordinary(raw,True)
    while n_questions<C["questions"] and diagnosed():
        pass
    assert next(events,None) is next(q_iter,None) is None
    return only,new_facts


def review(z,archive,source,stats,hold,cases,paid):
    head,_,initial = K.restore(source,z["start"],archive)
    fixed = tuple(map(K.prog,z["fixed"]))
    words = K.inherited_words(archive,z["start"])
    assert fixed==head.pair and canon(words)==z["inherited_fragments"]
    labs = {m:K.Feedback(fixed,words) for m in ARMS}
    experience = {m:P.Experience() for m in ARMS}
    live = {m:K.Live(initial) for m in ARMS}
    scope_credit = {m:{} for m in ARMS}
    costs = {m:Counter() for m in ARMS}
    rng = Random(z["seed"])
    booked = set()
    for epoch,c in enumerate(z["cycles"]):
        assert c["cycle"]==epoch
        roots,panel = c["roots"], {r["id"]:r for r in c["validation_roots"]}
        start_ids = {r["id"] for r in roots}
        assert not(start_ids & panel.keys() or (start_ids|panel.keys()) & booked)
        booked.update(start_ids)
        booked.update(panel)
        assert all(r["copy_seed"]==z["seed"] for r in (*roots,*panel.values()))
        for m,row in c["arms"].items():
            active,lab,mem,stat = live[m],labs[m],experience[m],stats[m]
            assert row["current"]==canon(active.state())
            om, added = check_practice(row,m,roots,active,lab,mem,epoch,rng,stat,scope_credit[m],costs[m])
            rules, candidate = program(lab,mem,active,epoch)
            assert (canon(rules),canon(candidate.state()))==(row["rules"],row["candidate"])
            independent = program(om,mem,active,epoch)[1] if om is not None else candidate
            v = row["validation"]
            assert set(v["current"])==set(panel)
            assert set(v["candidate"])==(set(panel) if active.id!=candidate.id else set())
            all_changes, events, displacement, proven, physical = [],[],[],[],[]
            costs[m]["verification"]+=sum(r["steps"] for r in panel.values())
            for k,raw in panel.items():
                before = v["current"][k]
                T.check(raw,before,active)
                costs[m]["verification"]+=before["steps"]
                if k not in v["candidate"]:
                    continue
                after = v["candidate"][k]
                T.check(raw,after,candidate)
                costs[m]["verification"]+=after["steps"]
                delta = effects(stat,before,after,"confirmation")
                all_changes.extend(delta)
                if raw["point"] and candidate.at(raw["point"])!=independent.at(raw["point"]):
                    displacement.append(k)
                    if 1 in delta and -1 not in delta:
                        proven.append(k)
                if raw["point"] and before["chosen"]!=after["chosen"]:
                    x = raw["point"]
                    a,b = K.prog(before["chosen"]), K.prog(after["chosen"])
                    f = lab.forecast(x["atoms"],a,b,H-raw["at"])
                    rid = f"whole/{k}"
                    fact,opened = lab.observe(rid,epoch,x["atoms"],a,b,(before["req"],after["req"]),f,"whole")
                    events.append(dict(task=k,fact=fact,opened=opened,forecast=f))
                    for label, p in (("before",before),("after",after)):
                        lab.archive_ordinary(x["public"],p,f"{rid}/{label}")
                    physical.append(dict(task=k,actual_choices=[before["chosen"],after["chosen"]],
                                         actual_results=[before["req"],after["req"]]))
            keep = 1 in all_changes and -1 not in all_changes
            assert (keep,canon(events),lab.logs)==(v["kept"],v["learned"],row["logs_after"])
            stat.update(proposals=candidate.id!=active.id,retained=keep,active_confirmation=bool(physical),
                        proposed_diff_if_without_rehearsal=candidate.id!=independent.id,
                        actual_decision_diff_if_without_rehearsal=bool(displacement),
                        kept_with_actual_repair_changed_by_rehearsal=keep and bool(proven))
            if keep:
                live[m] = candidate
                if proven:
                    scope_credit[m][candidate.id] = epoch
            if displacement or keep and added or any(q["came_from_missing"] and q["actual_contrast"] for q in added):
                cases.append(dict(seed=z["seed"],round=epoch,arm=m,committed_results=added,changed_choices=displacement,
                                  actual_repair_on_changed_choice=proven,verification=physical,kept=keep,
                                  actual_scope=rules,scope_if_omit_receipts=independent.state()))
    assert z["final"]==canon({m:p.state() for m,p in live.items()})
    for row in z["held"]:
        raw = row["raw"]
        assert raw["id"] not in booked
        booked.add(raw["id"])
        for m,v in row["actual"].items():
            current = live[m]
            T.check(raw,v,current)
            hold[raw["phase"]][m].update(tasks=1,both=all(v["req"]))
            if m!=ACTIVE:
                effects(hold[raw["phase"]]["attention_vs_"+m],v,row["actual"][ACTIVE],"paired")
            if raw["point"] and current.id in scope_credit[m] and current.at(raw["point"])!=current.parent.at(raw["point"]):
                stats[m]["held_use_of_kept_revision"]+=1
    paid.append(dict(seed=z["seed"],costs=costs))


def main():
    base = HERE/"run1"
    intro,native = [json.loads((base/a).read_bytes()) for a in ("start.json","native.json")]
    assert native["exit"]==native["optimizer_steps"]==0
    assert len(intro["pins"])==native["inputs"] and all(K.sha(a)==b for a,b in intro["pins"].items())
    original = [K.read(Path(a)) for a,_,_ in intro["cohort"]]
    sources = {(q["seed"],q["cycle"]):q for q in K.origins()}
    total,stats = Counter(), {m:Counter() for m in ARMS}
    hold = defaultdict(lambda:defaultdict(Counter))
    cases, costs = [],[]
    for f in sorted((base/"data").glob("*.gz")):
        z = K.read(f)
        arch = original[z["case"]]
        o = arch["origin"]
        assert z["archive"]==arch["seed"]
        review(z,arch,sources[o["seed"],o["cycle"]],stats,hold,cases,costs)
        total.update(tally(z))
    assert dict(total)==native["counts"] and len(costs)==native["counts"]["lives"]
    assert sum(v for k,v in total.items() if k.endswith("_steps"))==native["steps"]
    value = dict(native=native,roles=stats,held=hold,cases=cases,paid_by_seed=costs,native_replayed=0,
                 intervention="Only omit true precommitted pair rows, retain real regular responses and diagnostics. "
                              "An altered choice is a computation, not a claim of how the omitted alternative would have turned out.")
    d = HERE/"analysis1"
    d.mkdir()
    with (d/"summary.json").open("x",encoding="utf8") as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:value[k] for k in ("native","roles","held")},indent=2))


if __name__=="__main__":
    main()
