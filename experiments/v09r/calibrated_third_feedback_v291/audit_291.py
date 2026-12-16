"""Read the actual feedback, change of mind, whole-policy practice and later actions."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from math import exp, isclose, log
import gzip
import json

from run_291 import HERE, REPO, digest, enrol, follow, write
from audit_289 import LogArena, strict
from audit_286 import Recorded, physical, encode, on_first


CHECKS = (("local_read", "whole_read"), ("equal_trust", "feedback_trust"))


def assess(z, c):
    seed, arms = z["seed"], c["arms"]
    totals = {a: Counter() for a in ("enrol", *arms)}
    startup = [e for b in z["enrol"] for e in b["record"]["feedback"]["events"]]
    store = LogArena(startup, z["worlds"])
    first, active, link, cache = enrol(store, seed, c)
    assert not store.order and encode(first) == z["enrol"]
    assert (active is not None) == z["adopted"]
    assert encode(asdict(link) if link else None) == z["first_link"]

    def measure(arm, r):
        physical(r, z["worlds"][str(r["case"])])
        q = totals[arm]
        n = len(r["trace"])
        q["steps"] += n
        q["executions"] += 1
        q[r["role"]] += 1
        return n

    for r in startup:
        if r["kind"] == "run":
            measure("enrol", r)
    evidence = dict(seed=seed, entered=z["adopted"], totals=totals)
    if active is None:
        assert not z["history"] and not z["held"] and not z["final"]
        assert all(totals["enrol"][k] == v for k, v in z["totals"]["enrol"].items())
        return evidence

    actors = dict.fromkeys(arms, active)
    links = {a: {active: link} for a in arms}
    histories = {a: deepcopy(cache) for a in arms}
    trust = {a: {} for a in arms}
    held, matches, closes, paths = {}, {}, [], []
    seen_odds = {a: {} for a in arms}
    later = {}

    def hold(block):
        marked = held[block] = {}
        for region, group in z["held"][str(block)].items():
            assert set(group) == set(arms)
            marked[region] = {}
            for a, runs in group.items():
                assert len(runs) == c["held_each"]
                for r in runs:
                    assert r["role"] == "held" and on_first(r, actors[a]) is None
                    measure(a, r)
                marked[region][a] = [(r["case"], r["result"]) for r in runs]
            assert len({tuple(n for n, _ in v) for v in marked[region].values()}) == 1

    hold(0)
    for i, stage in enumerate(z["history"]):
        assert stage["region"] == c["regions"][i] and set(stage["arms"]) == set(arms)
        pos = (10+i)*1000
        n = c["discovery_ordinary"]+c["batches"]*c["ordinary_per_batch"]
        roots, panels = tuple(range(pos, pos+n)), tuple(range(pos+100, pos+100+c["panel"]))
        phase = {}
        for a, b in stage["arms"].items():
            prior = actors[a]
            old_link = links[a].get(prior)
            edges = (prior, old_link.parent) if old_link is not None else None
            q = totals[a]
            entries = b["generic"]["events"]+b["review"]+b["extra"]+b["complete"]
            tape = Recorded(entries)
            rebuilt, actor = follow(tape, roots, panels, prior, links[a], histories[a], trust[a], a, seed, i, c)
            assert not tape.order and encode(rebuilt) == b
            actors[a] = actor
            odds = seen_odds[a].get(edges, 0.)
            assert b["trust"] is None or isclose(b["trust"]["before"], odds, abs_tol=1e-12)
            ordinary, requested, answered, snapshots = [], {}, {}, {}
            raw, pairs, parent, paid, whole = {}, {}, {}, {}, {}
            phase[a] = answered

            for e in entries:
                k = e["kind"]
                if k in ("prefix_bank", "review_prefix"):
                    for s in e["prefixes"] if k == "prefix_bank" else e["sites"]:
                        assert s["case"] not in paid
                        paid[s["case"]] = s["paid"]
                        q["learning_steps"] += s["paid"]
                elif k in ("review_answer", "extra_parent_answer"):
                    f = e["data"]
                    case, t = f["case"], f["live"]["t"]
                    new, prev = raw["ordinary_review", case], parent[case]
                    assert new["trace"][:t] == prev["trace"][:t]
                    assert f["live"] == new["trace"][t]["at"] and f["parent"] == prev["trace"][t]["at"]
                    assert f["live"]["x"] == f["parent"]["x"] and f["live"]["action"] != f["parent"]["action"]
                    assert (f["live_result"], f["parent_result"]) == (new["result"], prev["result"])
                    pairs[case] = f
                    q["two_tried"] += 1
                elif k == "third_question":
                    case, plan = e["case"], e["plan"]
                    f = pairs[case]
                    assert case not in requested and (e["live"], e["parent"]) == (f["live_result"], f["parent_result"])
                    assert e["live"] != 3 and e["parent"] != 3 and case in e["eligible"]
                    options = e["proposals"]
                    assert {int(o) for o in options} == set(range(4))-{f["live"]["action"], f["parent"]["action"]}
                    for v in options.values():
                        for h in ("bridge_roots", "whole_roots"):
                            distinct = {x[0] for x in v[h]}
                            assert case not in distinct and len(distinct) == len(v[h]) <= c["neighbors"]
                        for h in ("local", "whole"):
                            assert all(0 < p < 1 for p in v[h]) and isclose(sum(v[h]), 1.)
                    w = 1/(1+exp(-odds))
                    chance = dict(local_read=0., whole_read=1., equal_trust=.5, feedback_trust=w)[a]
                    assert isclose(plan["log_odds"], odds, abs_tol=1e-12) and isclose(plan["whole_chance"], chance)
                    h = "whole" if plan["u"] < chance else "local"
                    off = "whole" if plan["u"] < .5 else "local"
                    assert plan["adviser"] == h and e["selected"] == plan["ranked"][h]
                    assert plan["without_calibration"] == plan["ranked"][off]
                    q["questions"] += 1
                    q["readers_disagree"] += plan["ranked"]["local"] != plan["ranked"]["whole"]
                    q["consultation_not_equal"] += h != off
                    q["action_not_equal"] += e["selected"] != plan["without_calibration"]
                    requested[case] = e
                    snapshots[case] = (w, h, off)
                elif k == "third_answer":
                    t3, rev = e["data"], e["trust"]
                    case, f = rev["case"], t3["pair"]
                    assert f == pairs[case] and case not in answered
                    ask, r = requested[case], raw["third_replay", case]
                    t, y = f["live"]["t"], r["result"]
                    assert r["trace"][:t] == parent[case]["trace"][:t] == raw["ordinary_review", case]["trace"][:t]
                    site = r["trace"][t]["at"]
                    assert site == t3["third"] and site["x"] == f["live"]["x"]
                    assert ask["selected"] == site["action"] == rev["action"] and y == t3["result"] == rev["result"]
                    good = strict([y], [ask["live"]]) and strict([y], [ask["parent"]])
                    assert good == e["improves_both"]
                    q["beats_both"] += good
                    q["third_both_goals"] += y == 3
                    q["third_loses_old_goal"] += bool((ask["live"]|ask["parent"])&~y)
                    w, h, off = snapshots[case]
                    v = ask["proposals"][str(ask["selected"])]
                    p, s = v["local"][y], v["whole"][y]
                    increment = log(s)-log(p)
                    assert (p, s) == (rev["local_likelihood"], rev["whole_likelihood"])
                    assert isclose(rev["before"], odds, abs_tol=1e-12)
                    assert isclose(rev["increment"], increment, abs_tol=1e-12)
                    assert isclose(rev["after"], odds+increment, abs_tol=1e-12)
                    odds += increment
                    q["shift_to_whole"] += increment > 0
                    q["shift_to_local"] += increment < 0
                    q["nll_local"] -= log(p)
                    q["nll_whole"] -= log(s)
                    q["nll_equal_belief"] -= log((p+s)/2)
                    q["nll_adaptive_belief"] -= log((1-w)*p+w*s)
                    answered[case] = dict(pair=f, actual=y, action=rev["action"], answer=e,
                                          selected_read=h, w=w, u=ask["plan"]["u"],
                                          equal_action=ask["plan"]["without_calibration"])
                    if a == "feedback_trust" and h != off:
                        paths.append(dict(kind="shift_changed_consultation", arm=a, block=i, case=case,
                                          **answered[case]))
                elif k == "run":
                    role, case = e["role"], e["case"]
                    assert (role, case) not in raw
                    raw[role, case] = e
                    steps = measure(a, e)
                    if role in ("review_parent", "extra_parent"):
                        parent[case] = e
                    if role in ("ordinary", "ordinary_review"):
                        steps -= paid.get(case, 0)
                        ordinary.append(case)
                        for mark in c["step_landmarks"]:
                            if q["learning_steps"]+steps <= mark:
                                q[f"ordinary_by_{mark}"] += 1
                                q[f"both_by_{mark}"] += e["result"] == 3
                        if a in later:
                            b0, prev, kept = later[a]
                            tick = on_first(e, prev)
                            edit = kept.layers[-1][0]
                            step = e["trace"][edit.at]["at"] if edit.at < len(e["trace"]) else None
                            if tick is not None and step is not None and step["action"] != prev.action(
                                    edit.at, step["x"], step["base"]):
                                q["ordinary_acts_differently_after_third_keep"] += 1
                                paths.append(dict(kind="retained_action", arm=a, adopted_block=b0, block=i,
                                                  case=case, first_difference=tick, result=e["result"]))
                    q["learning_steps"] += steps
                    if role.startswith("whole_"):
                        whole.setdefault(role.removeprefix("whole_"), []).append(e)

            assert set(answered) == set(requested) and tuple(ordinary) == roots
            assert sum(k in ("third_replay", "extra_parent") for k, _ in raw) <= c["extra_trials"]
            assert sum(k in ("diagnostic", "rehearsal", "review_parent", "third_replay", "extra_parent")
                       for k, _ in raw) <= 19
            assert all(tuple(r["case"] for r in v) == panels for v in whole.values())
            profiles = {name: [r["result"] for r in v] for name, v in whole.items()}
            assert profiles == b["choice"]["profiles"]
            role = b["choice"]["role"]
            assert role != "current" or not any(strict(v, profiles["current"]) for v in profiles.values())
            assert role == "current" or strict(profiles[role], profiles["current"])
            q["selected_"+role] += 1
            if b["trust"] is not None:
                assert isclose(b["trust"]["after"], odds, abs_tol=1e-12)
                seen_odds[a][edges] = odds
            if b["third_support"] is not None:
                explicit = b["third_support"]["support"]
                assert explicit and all(answered[n]["answer"]["improves_both"] for n in explicit)
                q["third_policies_tested_whole"] += 1
                q["third_whole_policies_strict"] += strict(profiles["third"], profiles["current"])
                q["third_whole_starts_improved"] += sum(strict([y], [x]) for x, y in
                                                       zip(profiles["current"], profiles["third"]))
                q["third_whole_starts_lost_goal"] += sum(bool(x&~y) for x, y in
                                                        zip(profiles["current"], profiles["third"]))
                closes.append(dict(arm=a, block=i, kept=role=="third", supports=explicit, starts=panels,
                                   current=profiles["current"], third=profiles["third"]))
            else:
                assert "third" not in profiles
            if role == "third":
                later[a] = (i, prior, actor)
            elif role != "current":
                later.pop(a, None)

        for a, b in CHECKS:
            ba, bb = stage["arms"][a], stage["arms"][b]
            if ba["actors"]["current"] != bb["actors"]["current"] or ba["lineage"] != bb["lineage"]:
                continue
            bin = matches.setdefault(a+"__"+b, [])
            for n, x in phase[a].items():
                y = phase[b].get(n)
                if y is not None and x["pair"] == y["pair"]:
                    if x["action"] == y["action"]:
                        assert x["actual"] == y["actual"]
                    bin.append(dict(block=i, case=n, **{a:x, b:y}))
        if i+1 in c["held_rounds"]:
            hold(i+1)

    assert all(encode(asdict(p)) == z["final"][a] for a, p in actors.items())
    for a, ts in z["totals"].items():
        assert all(totals[a][k] == v for k, v in ts.items())
    for a in arms:
        q = totals[a]
        assert q["questions"] == q["third_replay"] == q["shift_to_local"]+q["shift_to_whole"]
        assert q["ordinary"]+q["ordinary_review"] == len(c["regions"])*len(roots)
        assert q["learning_steps"] == q["steps"]-sum(len(r["trace"])
                   for group in z["held"].values() for region in group.values() for r in region[a])
    return dict(evidence, held=held, matches=matches, whole=closes, decision_changes=paths)


def main():
    out = HERE/"analysis1"
    out.mkdir()
    start = json.loads((HERE/"run1/start.json").read_bytes())
    end = json.loads((HERE/"run1/exit.json").read_bytes())
    assert end["code"] == end["parameter_updates"] == 0 and end["unchanged"]
    assert all(digest(REPO/p) == h for p, h in start["inputs"].items())
    c = start["contract"]
    folder = HERE/"run1/data"
    assert {p.name for p in folder.iterdir()} == {f"{k}.json.gz" for k in c["candidate_seeds"]}
    examined, overall = [], {a: Counter() for a in end["totals"]}
    contrasts = {a+"__"+b: Counter() for a, b in CHECKS}
    held = {i:{r: Counter() for r in c["held_regions"]} for i in c["held_rounds"]}
    for k in c["candidate_seeds"]:
        with gzip.open(folder/f"{k}.json.gz", "rt", encoding="utf8") as handle:
            z = json.load(handle)
        assert z["seed"] == k
        q = assess(z, c)
        examined.append(q)
        for a, t in q["totals"].items():
            overall[a].update(t)
        for a, b in CHECKS:
            name = a+"__"+b
            for e in q.get("matches", {}).get(name, []):
                p, v = e[a], e[b]
                x, y = p["actual"], v["actual"]
                contrasts[name]["matched"] += 1
                contrasts[name]["same_action"] += p["action"] == v["action"]
                if p["action"] != v["action"]:
                    direction = "second_better" if strict([y],[x]) else "first_better" if strict([x],[y]) else (
                                "same_end" if x == y else "trade")
                    contrasts[name][direction] += 1
        for i, zones in q.get("held", {}).items():
            for r, bank in zones.items():
                for a, ts in bank.items():
                    held[i][r][a] += sum(y == 3 for _, y in ts)
    assert [q["seed"] for q in examined if q["entered"]] == end["enrolled"]
    assert all(overall[a][k] == v for a, ts in end["totals"].items() for k, v in ts.items())
    write(out/"summary.json", dict(total=overall, contrasts=contrasts, held=held, seeds=examined, native=end))
    print(json.dumps(dict(contrast=contrasts, held=held, total=overall), indent=2))


if __name__ == "__main__":
    main()
