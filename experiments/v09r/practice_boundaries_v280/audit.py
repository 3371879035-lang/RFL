"""Verify true provenance, the same-menu acquisition intervention, and reuse in whole practice."""
from collections import Counter, defaultdict
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
import json

from study import HERE, V279, C, H, ARMS, ORDINARY, PRIOR, SCOPE, Feedback, Live, K, canon, nominate, options, prog
from boundary_value import ordered, outcome, signed

spec = spec_from_file_location("truth_of_v279_native", V279 / "audit.py")
truth = module_from_spec(spec)
spec.loader.exec_module(truth)


def replay(z, source, archive, roles, held, cases):
    old, _, inherited = K.restore(source, z["start"], archive)
    fixed = tuple(map(prog, z["fixed"]))
    fragments = K.inherited_words(archive, z["start"])
    assert fixed == old.pair and canon(fragments) == z["inherited_fragments"]
    learners = {m: Feedback(fixed, fragments) for m in ARMS}
    current = {m: Live(inherited) for m in ARMS}
    rng = Random(z["seed"])
    roots_seen = set()
    cost, first = {m: 0 for m in ARMS}, {m: {} for m in ARMS}
    for t, cycle in enumerate(z["cycles"]):
        assert t == cycle["cycle"]
        roots, panel = ({q["id"]: q for q in cycle[name]} for name in ("roots", "validation_roots"))
        assert not (roots.keys() & panel.keys() or (roots.keys() | panel.keys()) & roots_seen)
        roots_seen.update(roots)
        roots_seen.update(panel)
        assert all(x["copy_seed"] == z["seed"] for x in (*roots.values(), *panel.values()))
        menu = [(q, None) for q in roots.values()]
        for mode, row in cycle["arms"].items():
            s = roles[mode]
            lab = learners[mode]
            live = current[mode]
            assert row["current"] == canon(live.state())
            p = row["practice"]
            used = set()
            assert set(p["ordinary"]) == set(roots)
            cost[mode] += sum(r["steps"] for r in roots.values())
            for k, raw in roots.items():
                r = p["ordinary"][k]
                truth.check(raw, r, live)
                s.update(ordinary=1, ordinary_both=all(r["req"]), available=raw["point"] is not None)
                cost[mode] += r["steps"]
                lab.archive_ordinary(raw["point"]["public"] if raw["point"] else None, r, f"ordinary/{k}")
            changed = []
            shadow = deepcopy(lab) if any(q["boundary"] and q["boundary"]["changed"] for q in p["questions"]) else None
            openings = []
            for q in p["questions"]:
                got = nominate(lab, mode, menu, p["ordinary"], used, rng)
                (raw, _, a, b, how), forecast, slots, index, meta = got
                k = raw["id"]
                assert (k, slots, index) == (q["task"], q["options"], q["choice"])
                assert (canon(meta), canon(forecast), canon(how)) == (q["boundary"], q["forecast"], q["how"])
                replace = bool(meta and meta["changed"])
                assert k not in used and raw["point"] is not None and not all(p["ordinary"][k]["req"])
                pair, _ = ordered(a, b)
                old_rows = lab.index.get(pair, [])
                old_right = [r for r in old_rows
                             if outcome(signed(*(r["req"] if r["programs"] == (a, b) else r["req"][::-1]))) == 2]
                if meta is not None:
                    assert meta["supportive"] == [r["id"] for r in old_right]
                r = q["alternate"]
                u = p["ordinary"][k]
                truth.check(raw, r, live, b)
                assert q["unused_word"] == (b[0] not in lab.completed)
                spent = r["steps"]
                outs = u["req"], r["req"]
                cat = outcome(signed(*outs))
                cost[mode] += spent
                rid = f"practice/{k}"
                x = raw["point"]["atoms"]
                if replace:
                    changed.append(rid)
                fact, opened = lab.observe(rid, t, x, a, b, outs, forecast, "practice")
                assert (canon(fact), canon(opened)) == (q["fact"], q["opened"])
                lab.archive_ordinary(raw["point"]["public"], r, rid)
                used.add(k)
                if shadow is not None and not replace:
                    f = shadow.forecast(x, a, b, H - raw["at"])
                    shadow.observe(rid, t, x, a, b, outs, f, "practice")
                retest = bool(old_right)
                s.update(questions=1, retest=retest, changed_question=replace, changed_retest=replace and retest,
                         seen_pair=bool(old_rows) or forecast["exact"] > 0,
                         newly_opened=opened is not None, changed_opened=replace and opened is not None,
                         retest_favored=retest and cat == 2, retest_pure_reverse=retest and cat == 0,
                         retest_tradeoff=retest and cat == 3, retest_equal=retest and cat == 1)
                if retest:
                    s["retest_no_adverse_possible"] += not any(u["req"])
                    first[mode].setdefault("supported_pair_retest", cost[mode])
                    if cat in (0, 3):
                        first[mode].setdefault("supported_pair_new_adverse", cost[mode])
                if replace and meta["forecast"] is not None and not any(u["req"]):
                    p_bad = meta["forecast"][0] + meta["forecast"][3]
                    s["changed_on_impossible_loss"] += p_bad > 0
                    cases.append(dict(kind="physical_support_limit", seed=z["seed"], cycle=t,
                                      task=k, actual=outs, incompatible_forecast_mass=p_bad))
                if opened and replace:
                    witnesses = {r["id"]: r for r in old_rows}
                    reference = witnesses[opened["contrast"][0]]
                    openings.append(dict(new_receipt=fact, earlier_receipt=reference,
                                         gate=opened["gate"], choice=q["boundary"]))
            assert len(used) <= C["questions"]
            if len(used) < C["questions"]:
                assert not options(lab, menu, p["ordinary"], used)
            rules = lab.draft(t)
            assert canon(rules) == row["rules"]
            candidate = live.add(rules)
            assert canon(candidate.state()) == row["candidate"]
            other = live.add(shadow.draft(t)) if shadow is not None else candidate
            changed_phenotype = []
            v = row["validation"]
            assert set(v["current"]) == set(panel)
            assert set(v["candidate"]) == (set(panel) if candidate.id != live.id else set())
            changes, reeval, learned, displaced = [], [], [], []
            for k, raw in panel.items():
                bef = v["current"][k]
                truth.check(raw, bef, live)
                if k not in v["candidate"]:
                    continue
                aft = v["candidate"][k]
                truth.check(raw, aft, candidate)
                ef = K.delta(bef["req"], aft["req"])
                changes.extend(ef)
                s.update(verified_pairs=1, fix=1 in ef and -1 not in ef, harm=-1 in ef)
                point = raw["point"]
                if point and candidate.at(point) != other.at(point):
                    changed_phenotype.append(k)
                if point and bef["chosen"] != aft["chosen"]:
                    changed_outcome = dict(task=k, real_choices=[bef["chosen"], aft["chosen"]],
                                           real_requirements=[bef["req"], aft["req"]])
                    displaced.append(changed_outcome)
                    a, b = prog(bef["chosen"]), prog(aft["chosen"])
                    f = lab.forecast(point["atoms"], a, b, H - raw["at"])
                    fid = f"whole/{k}"
                    fact, opened = lab.observe(fid, t, point["atoms"], a, b, (bef["req"], aft["req"]), f, "whole")
                    learned.append(dict(task=k, fact=fact, opened=opened, forecast=f))
                    for tag, q in (("before", bef), ("after", aft)):
                        lab.archive_ordinary(point["public"], q, f"{fid}/{tag}")
            kept = 1 in changes and -1 not in changes
            assert kept == v["kept"] and v["learned"] == canon(learned) and row["logs_after"] == lab.logs
            s.update(drafts=candidate.id != live.id, retained=kept,
                     different_proposal_without_changed_receipts=candidate.id != other.id,
                     different_validation_action_without_changed_receipts=bool(changed_phenotype),
                     kept_after_action_changed_by_receipts=kept and bool(changed_phenotype))
            if openings or changed_phenotype:
                cases.append(dict(kind="proposal_chain", seed=z["seed"], cycle=t, mode=mode,
                                  new_condition=openings, implicated_receipts=changed, adoption=kept,
                                  nominations={"actual": rules, "omit_keys": other.layers[len(live.layers):]},
                                  physically_different_choices=displaced,
                                  off_counterfactual_choice_only=changed_phenotype))
            if kept:
                current[mode] = candidate
    assert canon({m: p.state() for m, p in current.items()}) == z["final"]
    for row in z["held"]:
        raw = row["raw"]
        assert raw["id"] not in roots_seen
        roots_seen.add(raw["id"])
        region = held[raw["phase"]]
        for m, r in row["actual"].items():
            truth.check(raw, r, current[m])
            region[m].update(tasks=1, both=all(r["req"]))
            if m != SCOPE:
                d = K.delta(r["req"], row["actual"][SCOPE]["req"])
                region["scope_vs_"+m].update(tasks=1, fix=1 in d and -1 not in d, harm=-1 in d)
    return dict(seed=z["seed"], costs=cost, first=first)


def main():
    base = HERE / "run1"
    start, native = [json.loads((base / p).read_bytes()) for p in ("start.json", "native.json")]
    assert native["exit"] == native["optimizer_steps"] == 0
    assert len(start["pins"]) == native["inputs"] and all(K.sha(p) == h for p, h in start["pins"].items())
    archive = [K.read(Path(p)) for p, _, _ in start["cohort"]]
    origin = {(r["seed"], r["cycle"]): r for r in K.origins()}
    metric = {m: Counter() for m in ARMS}
    held, cases, cost = defaultdict(lambda: defaultdict(Counter)), [], []
    counts = Counter()
    for f in sorted((base / "data").glob("*.gz")):
        z = K.read(f)
        a = archive[z["case"]]
        x = a["origin"]
        assert z["archive"] == a["seed"]
        cost.append(replay(z, origin[x["seed"], x["cycle"]], a, metric, held, cases))
        counts.update(K.tally(z))
    assert len(cost) == native["counts"]["lives"] and dict(counts) == native["counts"]
    assert sum(n for k, n in counts.items() if k.endswith("_steps")) == native["steps"]
    result = dict(native=native, roles=metric, held=held, cost_by_seed=cost, cases=cases,
                  limit="Omitting actual selected answers only checks inference with the other actual answers fixed. "
                  "Nothing is inferred about unexecuted programmes, omitted next world tasks, or unobserved outcomes.")
    target = HERE / "analysis1"
    target.mkdir()
    with (target / "summary.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: result[k] for k in ("native", "roles", "held")}, indent=2))


if __name__ == "__main__":
    main()
