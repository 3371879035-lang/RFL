"""Stored physical replay plus same-answer prospective scoring of two explanations."""
from collections import Counter, defaultdict
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from math import log, isclose
from pathlib import Path
from random import Random
import json

from run_trial import (C, H, K, P, HERE, V279, ARMS, ORDINARY, RELATIVE, INDEPENDENT, CONDITIONED,
                       Feedback, Live, canon, prog, nominate, labs, inferred, ordered)
from observed_law import code, relation, project

S = spec_from_file_location("native_v279_semantics_for_v281", V279 / "audit.py")
T = module_from_spec(S)
S.loader.exec_module(T)


def assess(z, a, source, stats, held, paired, cases):
    old, _, initial = K.restore(source, z["start"], a)
    fixed = tuple(map(prog, z["fixed"]))
    fragments = K.inherited_words(a, z["start"])
    assert fixed == old.pair and canon(fragments) == z["inherited_fragments"]
    e = {m: Feedback(fixed, fragments) for m in ARMS}
    live = {m: Live(initial) for m in ARMS}
    rng = Random(z["seed"])
    seen = set()
    local = {m: defaultdict(Counter) for m in ARMS}
    costs, first = Counter(), {m: {} for m in ARMS}
    for epoch, c in enumerate(z["cycles"]):
        assert epoch == c["cycle"]
        roots, panel = ({q["id"]: q for q in c[name]} for name in ("roots", "validation_roots"))
        assert not (roots.keys() & panel.keys() or (roots.keys() | panel.keys()) & seen)
        seen.update(roots)
        seen.update(panel)
        assert all(x["copy_seed"] == z["seed"] for x in (*roots.values(), *panel.values()))
        menu = [(r, None) for r in roots.values()]
        for m, row in c["arms"].items():
            current, model, s = live[m], e[m], stats[m]
            assert canon(current.state()) == row["current"]
            p = row["practice"]
            costs[m] += sum(q["steps"] for q in roots.values())
            assert set(p["ordinary"]) == set(roots)
            for k, raw in roots.items():
                r = p["ordinary"][k]
                T.check(raw, r, current)
                s.update(ordinary=1, ordinary_both=all(r["req"]), open=raw["point"] is not None)
                costs[m] += r["steps"]
                model.archive_ordinary(raw["point"]["public"] if raw["point"] else None, r, f"ordinary/{k}")
            used, targeted, changed_opened = set(), [], []
            mark = m == CONDITIONED and any(r["evidence_model"]["changed"] for r in p["questions"])
            shadow = deepcopy(model) if mark else None
            for q in p["questions"]:
                picked = nominate(model, m, menu, p["ordinary"], used, rng)
                (raw, _, u, v, how), predict, count, chosen, meta = picked
                key = raw["id"]
                assert (key, count, chosen, canon(how)) == (q["task"], q["options"], q["choice"], q["how"])
                assert (canon(predict), canon(meta)) == (q["forecast"], q["evidence_model"])
                before, after = p["ordinary"][key], q["alternate"]
                assert key not in used and raw["point"] and not all(before["req"])
                T.check(raw, after, current, v)
                assert q["unused_word"] == (v[0] not in model.completed)
                c0, t0 = code(before["req"]), code(after["req"])
                poss = {relation(c0, j) for j in range(4)}
                # Same model history and observation menu; only the prospective readout is varied.
                offers = P.options(model, menu, p["ordinary"], used)
                bank, plans = labs(model, offers, p["ordinary"])
                i = inferred(bank, plans, offers, chosen, False)
                j = inferred(bank, plans, offers, chosen, True)
                for f in (i, j):
                    assert f["known"] == c0 and f["relative"] == project(f["absolute"], c0)
                    assert all((v > 0) == (k in poss) for k, v in enumerate(f["relative"]))
                    assert isclose(sum(f["absolute"]), 1., abs_tol=1e-12)
                if m in (INDEPENDENT, CONDITIONED):
                    expect = (i if m == INDEPENDENT else j)
                    assert all(canon(val) == meta[k] for k, val in expect.items())
                    assert meta["independent"] == canon(i)
                slot = "first_pair" if not i["n"] else "same_result_seen" if i["matching_current"] else "only_different_result_seen"
                for which in ("all", slot):
                    f = local[m][which]
                    f.update(n=1, independent=-log(i["absolute"][t0]), conditioned=-log(j["absolute"][t0]),
                             improved=j["absolute"][t0] > i["absolute"][t0]+1e-12,
                             worsened=j["absolute"][t0]+1e-12 < i["absolute"][t0])
                if m == RELATIVE and meta["forecast"] is not None:
                    unable = sum(v for k, v in enumerate(meta["forecast"]) if k not in poss)
                    s.update(relative_scored=1, relative_incompatible=unable > 0)
                    s["relative_incompatible_mass"] += unable
                changed = m == CONDITIONED and meta["changed"]
                outs = before["req"], after["req"]
                x = raw["point"]["atoms"]
                identity = f"practice/{key}"
                pair, _ = ordered(u, v)
                right = [f for f in model.index.get(pair, [])
                         if relation(*map(code, f["req"] if f["programs"] == (u, v) else f["req"][::-1])) == 2]
                cat = relation(c0, t0)
                cost = costs[m] + after["steps"]
                costs[m] = cost
                if cat == 2:
                    first[m].setdefault("first_stated_useful", cost)
                if right and cat in (0, 3):
                    first[m].setdefault("first_prior_useful_new_harm", cost)
                fact, opened = model.observe(identity, epoch, x, u, v, outs, predict, "practice")
                assert (canon(fact), canon(opened)) == (q["fact"], q["opened"])
                model.archive_ordinary(raw["point"]["public"], after, identity)
                used.add(key)
                if changed:
                    targeted.append(identity)
                    if opened or cat in (0, 3):
                        changed_opened.append(dict(id=identity, effect=cat, opened=opened, requirements=outs,
                                                  independent_outcome_p=i["absolute"][t0],
                                                  conditioned_outcome_p=j["absolute"][t0],
                                                  would_try_independent=(meta["independent_task"],meta["independent_program"])))
                elif shadow is not None:
                    shadow.observe(identity, epoch, x, u, v, outs, shadow.forecast(x, u, v, H-raw["at"]), "practice")
                s.update(questions=1, observed_scored=1, prior_useful_same_pair=bool(right),
                         actual_reversal_after_positive=bool(right) and cat == 0,
                         actual_tradeoff_after_positive=bool(right) and cat == 3,
                         changed=changed, changed_with_seen_current=changed and i["matching_current"] > 0,
                         changed_opens=changed and opened is not None,
                         changed_actual_harm=changed and cat in (0, 3))
            if len(used) < C["questions"]:
                assert not P.options(model, menu, p["ordinary"], used)
            rules = model.draft(epoch)
            candidate = current.add(rules)
            omitted = current.add(shadow.draft(epoch)) if shadow is not None else candidate
            assert (canon(rules), canon(candidate.state())) == (row["rules"], row["candidate"])
            validation = row["validation"]
            assert set(validation["current"]) == set(panel)
            assert set(validation["candidate"]) == (set(panel) if candidate.id != current.id else set())
            verify, learned, displace, raw_diffs = [], [], [], []
            for key, raw in panel.items():
                bef = validation["current"][key]
                T.check(raw, bef, current)
                if key not in validation["candidate"]:
                    continue
                aft = validation["candidate"][key]
                T.check(raw, aft, candidate)
                ef = K.delta(bef["req"], aft["req"])
                s.update(physical_validation_pairs=1, verification_fix=1 in ef and -1 not in ef,
                         verification_harm=-1 in ef)
                verify.extend(ef)
                x = raw["point"]
                if x and candidate.at(x) != omitted.at(x):
                    displace.append(key)
                if x is not None and bef["chosen"] != aft["chosen"]:
                    u, v = prog(bef["chosen"]), prog(aft["chosen"])
                    effect = model.forecast(x["atoms"], u, v, H-raw["at"])
                    identity = f"whole/{key}"
                    f, event = model.observe(identity, epoch, x["atoms"], u, v, (bef["req"],aft["req"]),
                                             effect, "whole")
                    learned.append(dict(task=key, fact=f, opened=event, forecast=effect))
                    raw_diffs.append(dict(task=key, choices=(u,v), actual=(bef["req"],aft["req"])))
                    for label, run in (("before",bef), ("after", aft)):
                        model.archive_ordinary(x["public"], run, f"{identity}/{label}")
            kept = 1 in verify and -1 not in verify
            assert kept == validation["kept"] and canon(learned) == validation["learned"]
            assert model.logs == row["logs_after"]
            s.update(proposals=candidate.id != current.id, kept=kept,
                     draft_changed_by_targeted_answers=candidate.id != omitted.id,
                     observed_validation_decision_changed_by_targeted_answers=bool(displace),
                     kept_with_decision_changed_by_targeted_answers=kept and bool(displace))
            if kept:
                live[m] = candidate
            if changed_opened or displace:
                cases.append(dict(seed=z["seed"], cycle=epoch, mode=m, changed_questions=targeted,
                                  changed_openings_or_adverse=changed_opened, true_actions=raw_diffs,
                                  different_decisions_after_omitting=displace, kept=kept,
                                  actual_rules=rules, omitted_rules=omitted.layers[len(current.layers):]))
    assert z["final"] == canon({m: a.state() for m, a in live.items()})
    for row in z["held"]:
        r = row["raw"]
        assert r["id"] not in seen
        seen.add(r["id"])
        bucket = held[r["phase"]]
        for m, obs in row["actual"].items():
            T.check(r, obs, live[m])
            bucket[m].update(tasks=1, both=all(obs["req"]))
            if m != CONDITIONED:
                effect = K.delta(obs["req"], row["actual"][CONDITIONED]["req"])
                bucket["cond_vs_"+m].update(tasks=1, fix=1 in effect and -1 not in effect, harm=-1 in effect)
    paired.append(dict(seed=z["seed"], by_mode=local, costs=costs, first=first))


def main():
    folder = HERE / "run1"
    start, native = [json.loads((folder / f).read_bytes()) for f in ("start.json","native.json")]
    assert native["exit"] == native["optimizer_steps"] == 0
    assert len(start["pins"]) == native["inputs"] and all(K.sha(p) == s for p,s in start["pins"].items())
    a = [K.read(Path(p)) for p,_,_ in start["cohort"]]
    sources = {(r["seed"],r["cycle"]):r for r in K.origins()}
    stats = {m: Counter() for m in ARMS}
    held, per_seed, examples = defaultdict(lambda: defaultdict(Counter)), [], []
    count = Counter()
    for f in sorted((folder/"data").glob("*.gz")):
        z = K.read(f)
        ar = a[z["case"]]
        o = ar["origin"]
        assert z["archive"] == ar["seed"]
        assess(z, ar, sources[o["seed"],o["cycle"]], stats, held, per_seed, examples)
        count.update(K.tally(z))
    assert len(per_seed) == native["counts"]["lives"] and dict(count) == native["counts"]
    assert sum(v for k,v in count.items() if k.endswith("_steps")) == native["steps"]
    combined = {m: defaultdict(Counter) for m in ARMS}
    for r in per_seed:
        for m, sub in r["by_mode"].items():
            for category, values in sub.items():
                combined[m][category].update(values)
    o = dict(native=native, roles=stats, held=held, prospective_same_receipt=combined,
             cost_and_predictions_by_seed=per_seed, cases=examples, new_environment_calls=0,
             readback_limit="Explained decisions omit received results while retaining other received data and trial opportunities. "
             "Never execute or infer counterfactual results, nor read held results in selection.")
    out = HERE / "analysis1"
    out.mkdir()
    with (out/"summary.json").open("x",encoding="utf8") as f:
        json.dump(o,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({k:o[k] for k in ("native","roles","held","prospective_same_receipt")}, indent=2))


if __name__ == "__main__":
    main()
