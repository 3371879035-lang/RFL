"""Rebuild prospective snapshots and compare the raw whole executions on their true disagreements."""
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from math import log
from pathlib import Path
from random import Random
import json

from run_prospective import (HERE, V281, ARMS, RANDOM, DIAGNOSTIC, PAIRED, ALL, C, H, R, K,
                             Experience, Live, Feedback, prog, canon, build, observer_targets, tally)
from prospective import current_probability, fit_current, forecast
from observed_law import code

spec = spec_from_file_location("old_trajectory_semantics_for_v282", R.V279/"audit.py")
T = module_from_spec(spec)
spec.loader.exec_module(T)


def count_effect(s, a, b, label):
    d = K.delta(a["req"],b["req"])
    s.update({label+"_pairs":1, label+"_fix":1 in d and -1 not in d,
              label+"_harm":-1 in d, label+"_equal":not any(d),
              label+"_tradeoff":1 in d and -1 in d})


def prior_routine(stats, mem, lab, u, x, actual):
    d = code(actual["req"])
    a,b = [current_probability(fit_current(mem.samples(lab,u,m),None),x)[d] for m in (False,True)]
    stats.update(n=1, paired=-log(a), ordinary=-log(b), ordinary_more=b>a+1e-12,
                 paired_more=a>b+1e-12, success=all(actual["req"]))


def replay(z, archive, source, stats, compare, hold, details, forecasts):
    init, _, original = K.restore(source,z["start"],archive)
    fixed = tuple(map(prog,z["fixed"]))
    fragments = K.inherited_words(archive,z["start"])
    assert fixed == init.pair and canon(fragments) == z["inherited_fragments"]
    methods = {m:Feedback(fixed,fragments) for m in ARMS}
    live = {m:Live(original) for m in ARMS}
    memoirs = {m:Experience() for m in ARMS}
    rng = Random(z["seed"])
    booked = set()
    for epoch, frame in enumerate(z["cycles"]):
        assert epoch==frame["cycle"]
        roots, panel = ({q["id"]:q for q in frame[key]} for key in ("roots","validation_roots"))
        assert not (roots.keys() & panel.keys() or (roots.keys()|panel.keys()) & booked)
        booked.update(roots)
        booked.update(panel)
        assert all(r["copy_seed"]==z["seed"] for r in (*roots.values(),*panel.values()))
        pool = [(r,None) for r in roots.values()]
        ahead = [(r,None) for r in panel.values()]
        for m, r in frame["arms"].items():
            lab, current, mem, role = methods[m], live[m], memoirs[m], stats[m]
            assert canon(current.state())==r["current"]
            bank = r["practice"]
            assert set(bank["ordinary"]) == set(roots)
            # These are genuinely next ordinary episodes relative to the immutable prior memory.
            for key, raw in roots.items():
                value = bank["ordinary"][key]
                T.check(raw,value,current)
                role.update(ordinary=1,both=all(value["req"]),checkpoints=raw["point"] is not None)
                x = raw["point"]
                if x:
                    u = current.at(x)
                    prior_routine(forecasts[m],mem,lab,u,x["atoms"],value)
                lab.archive_ordinary(x["public"] if x else None,value,f"ordinary/{key}")
            used = set()
            for q in bank["questions"]:
                method = R.ORDINARY if m == RANDOM else R.CONDITIONED
                saved = R.nominate(lab,method,pool,bank["ordinary"],used,rng)
                (raw,_,a,b,how), pred, n, j, explanation = saved
                k = raw["id"]
                assert (k,n,j,canon(how))==(q["task"],q["options"],q["choice"],q["how"])
                assert (canon(pred),canon(explanation))==(q["forecast"],q["evidence_model"])
                assert k not in used and raw["point"] and not all(bank["ordinary"][k]["req"])
                after = q["alternate"]
                T.check(raw,after,current,b)
                assert q["unused_word"]==(b[0] not in lab.completed)
                identity = f"practice/{k}"
                vals = bank["ordinary"][k]["req"],after["req"]
                fact, opened = lab.observe(identity,epoch,raw["point"]["atoms"],a,b,vals,pred,"practice")
                assert (canon(fact),canon(opened))==(q["fact"],q["opened"])
                lab.archive_ordinary(raw["point"]["public"],after,identity)
                used.add(k)
                role.update(questions=1, practice_fix=fact["y"]==2, practice_harm=-1 in fact["delta"])
            if len(used)<C["questions"]:
                assert not R.P.options(lab,pool,bank["ordinary"],used)
            for k,raw in roots.items():
                mem.observe(raw["point"],bank["ordinary"][k])
            rules = lab.draft(epoch)
            active = build(m,current,rules,lab,mem)
            assert (canon(rules),canon(active.state())) == (r["rules"],r["candidate"])
            opportunity_to_change=False
            observer = r["observer"]
            alt_moves, omitted = {}, None
            if m == ALL:
                alt = build(PAIRED,current,rules,lab,mem)
                omitted = build(ALL,current,rules,lab,mem,omit_success=True)
                assert canon(alt.state()) == observer["paired"]
                keys = {r["id"] for r,_ in observer_targets(ahead,active,alt)}
                assert keys == set(observer["realised"])
                for k in keys:
                    T.check(panel[k],observer["realised"][k],alt)
                    alt_moves[k] = observer["realised"][k]
                compare["study_rounds"] += bool(keys)
            else:
                assert observer is None
            v = r["validation"]
            assert set(v["current"])==set(panel)
            assert set(v["candidate"])==(set(panel) if active.id!=current.id else set())
            effects, events = [],[]
            # State and candidate observer choices above were rebuilt before reading any outcome here.
            for key, raw in panel.items():
                before = v["current"][key]
                T.check(raw,before,current)
                if key not in v["candidate"]:
                    assert key not in alt_moves
                    continue
                after = v["candidate"][key]
                T.check(raw,after,active)
                x = raw["point"]
                ef = K.delta(before["req"],after["req"])
                effects.extend(ef)
                count_effect(role,before,after,"actual_verification")
                changed = before["chosen"] != after["chosen"]
                role["changed_programme"] += changed
                opportunity_to_change |= changed
                if m == ALL and x:
                    compare["decisions_sampled"]+=1
                    compare["different_if_omit_ordinary_success"]+=active.at(x)!=omitted.at(x)
                if key in alt_moves:
                    b = alt_moves[key]
                    count_effect(compare,b,after,"all_vs_pair")
                    count_effect(compare,before,after,"all_vs_before")
                    count_effect(compare,before,b,"pair_vs_before")
                    compare.update(all_keeps_incumbent=after["chosen"]==before["chosen"],
                                   all_makes_new_move=after["chosen"]!=before["chosen"],
                                   current_already_both=all(before["req"]))
                    u,y = prog(before["chosen"]),prog(b["chosen"])
                    h = tuple(sorted((u,y)))
                    # Count prior physical responses for this exact programme pair, by the same current endpoint.
                    # Current panel chronological updates are excluded from the ordinary-vs-pair decision.
                    old_rows = lab.index.get(h,[])
                    historical = [q for q in old_rows if q["cycle"]!=epoch or q["kind"]!="whole"]
                    both_seen = sum(code(q["req"][0] if q["programs"]==(u,y) else q["req"][1])==3
                                    for q in historical)
                    compare["no_prior_complete_current_in_exact_pair"] += both_seen==0
                    if before["req"]!=b["req"] or after["req"]!=b["req"]:
                        r1 = next(q for q in active.rules if q["a"]==u and q["b"]==y)
                        r0 = next(q for q in alt.rules if q["a"]==u and q["b"]==y)
                        p1,p0 = forecast(r1,x["atoms"]),forecast(r0,x["atoms"])
                        details.append(dict(seed=z["seed"],cycle=epoch,task=key,
                                            choices=[before["chosen"],after["chosen"],b["chosen"]],
                                            physical=[before["req"],after["req"],b["req"]],
                                            current_both_probability=[p1["incumbent"][3],p0["incumbent"][3]],
                                            ex_ante_signed=[p1["advantage"],p0["advantage"]],
                                            prior_complete_current=both_seen,
                                            same_action_if_remove_success=omitted.at(x)==active.at(x)))
                if x and changed:
                    a,b = prog(before["chosen"]),prog(after["chosen"])
                    pred = lab.forecast(x["atoms"],a,b,H-raw["at"])
                    ident = f"whole/{key}"
                    fact, event = lab.observe(ident,epoch,x["atoms"],a,b,(before["req"],after["req"]),pred,"whole")
                    events.append(dict(task=key,fact=fact,opened=event,forecast=pred))
                    for tag, side in (("before",before),("after",after)):
                        lab.archive_ordinary(x["public"],side,f"{ident}/{tag}")
            kept = 1 in effects and -1 not in effects
            assert kept == v["kept"] and canon(events) == v["learned"] and lab.logs==r["logs_after"]
            role.update(proposed=active.id!=current.id, distinct_at_some_checkpoint=opportunity_to_change,
                        kept=kept)
            if kept:
                live[m]=active
    assert canon({m:p.state() for m,p in live.items()})==z["final"]
    for row in z["held"]:
        raw = row["raw"]
        assert raw["id"] not in booked
        booked.add(raw["id"])
        region = hold[raw["phase"]]
        for m, r in row["actual"].items():
            T.check(raw,r,live[m])
            region[m].update(n=1,both=all(r["req"]))
            if m != ALL:
                count_effect(region["all_vs_"+m],r,row["actual"][ALL],"held")


def main():
    base = HERE/"run1"
    start,native = [json.loads((base/f).read_bytes()) for f in ("start.json","native.json")]
    assert native["exit"]==native["optimizer_steps"]==0
    assert native["inputs"]==len(start["pins"]) and all(K.sha(p)==s for p,s in start["pins"].items())
    ancestry = [K.read(Path(p)) for p,_,_ in start["cohort"]]
    sources = {(r["seed"],r["cycle"]):r for r in K.origins()}
    role = {m:Counter() for m in ARMS}
    hold = defaultdict(lambda:defaultdict(Counter))
    physical, comments, verified = Counter(),[],Counter()
    forecasts = {m:Counter() for m in ARMS}
    for f in sorted((base/"data").glob("*.gz")):
        z = K.read(f)
        ar = ancestry[z["case"]]
        assert ar["seed"]==z["archive"]
        o = ar["origin"]
        replay(z,ar,sources[o["seed"],o["cycle"]],role,physical,hold,comments,forecasts)
        verified.update(tally(z))
    assert dict(verified)==native["counts"]
    assert sum(v for k,v in verified.items() if k.endswith("_steps"))==native["steps"]
    out = dict(native=native,roles=role,same_history_actual_observer=physical,held=hold,
               marginal_prequential=forecasts,explicit_cases=comments,new_environment_calls=0,
               note="Marginal prequential scores use only the exact current programme and pre-batch memories, "
                    "without prospective paired candidate scope splitting. Observer comparisons are on physical policy disagreements, "
                    "both tried exactly on the same new world and no observer feedback enters the learner.")
    path = HERE/"analysis1"
    path.mkdir()
    with (path/"summary.json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:v for k,v in out.items() if k!="explicit_cases"},indent=2))


if __name__=="__main__":
    main()
