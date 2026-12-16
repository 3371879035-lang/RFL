"""Verify stored facts and replay decisions against receipts; zero simulator calls."""
from collections import Counter
from random import Random
import gzip
import json

from run import HERE, REPO, digest, jsonfile
from rfl_practice import FeedbackHead, Policy, relation
from rfl_practice.loop import Case, choice, rounds


def wire(x):
    return json.loads(json.dumps(x, allow_nan=False))


def dispatch_check(world, e):
    """Independent tick recurrence on stored exogenous tape, no imports from the port."""
    todo = [j[2] for j in world["jobs"]]
    heat = world["initial_heat"]
    first = None
    criteria = [True, True]
    for t, record in enumerate(e["trace"]):
        assert any(todo) and 0 <= t < 14
        active = [i for i, j in enumerate(world["jobs"]) if j[0] <= t and todo[i]]
        job = min(active, key=lambda i: (world["jobs"][i][1], i)) if active else -1
        if t < len(e["programme"]):
            act = e["programme"][t]
        elif job < 0:
            act = 0
        else:
            slack = world["jobs"][job][1] - t
            congested = todo[job] >= 2*max(slack, 1) or sum(todo[i] for i in active) >= 8
            act = 3 if congested and heat+world["intake"] <= 5 else (
                1 if heat >= 5 and max(slack, 1) >= todo[job] else 2)
        assert 0 <= act <= 3
        cool, jam, boost_limit = world["disturbances"][t]
        done = min(todo[job], act-int(act == 3 and boost_limit)) if job >= 0 else 0
        if job >= 0:
            todo[job] -= done
        heat = max(0, heat + (2*act-3) - int(cool) + int(done > 0 and jam))
        broke = done > 0 and heat > world["cutoff"]
        missed = any(j[1] == t+1 and todo[i] > 0 for i, j in enumerate(world["jobs"]))
        assert record == [t, act, job, done, heat, broke, todo]
        criteria[0] &= not missed
        criteria[1] &= not broke
        if first is None and (broke or missed):
            first = t+1
    assert not any(todo) or len(e["trace"]) == 14
    assert e["result"] == int(criteria[0] and not any(todo))+2*int(criteria[1])
    assert e["fragments"] == sorted({r[1] for r in e["trace"]})
    return first


def chase_check(e):
    steps = e["trace"]
    assert 0 < len(steps) <= 128
    assert not any(s[3] for s in steps[:-1]) and (steps[-1][3] or len(steps) == 128)
    assert e["result"] == int(len(steps) == 128 and not steps[-1][3])+2*int(any(s[2] > 0 for s in steps))
    assert [s[0] for s in steps[:len(e["programme"])]] == e["programme"][:len(steps)]
    last_dash = -100
    for tick, (act, hero, pickup, caught, buffs) in enumerate(steps):
        assert 0 <= act < 16 and all(0 <= k <= 63 for k in hero)
        assert 0 <= pickup <= 10 and 0 <= buffs <= 2
        if act >= 8:
            assert tick-last_dash >= 32
            last_dash = tick
    assert e["fragments"] == sorted({row[0] for row in steps})


class Receipts:
    """Offer no feedback besides the next physically executed, matching command."""
    def __init__(self, events, chase):
        self.stack = iter(e for e in events if e["event"] == "execution")
        self.chase = chase

    def menu(self, _case, plan, fragments):
        width = 16 if self.chase else 4
        options = {(), *((i,) for i in range(width))}
        if len(plan) == 1:
            options |= {plan+(f,) for f in fragments if not self.chase or plan[0] < 8 or f < 8}
        return tuple(sorted(options-{plan}))

    def run(self, case, programme):
        from rfl_practice.loop import Receipt
        e = next(self.stack)
        assert e["case"] == case.id and tuple(e["programme"]) == programme
        return Receipt(e["result"], tuple(e["fragments"]), tuple(e["trace"]))


def case(z, i, chase):
    w = z["worlds"][str(i)]
    if chase:
        return Case(i, tuple(w["frame"]), (), 128)
    _, due, size = w["jobs"][0]
    release, _, order = w["jobs"][1]
    return Case(i, (w["initial_heat"], w["intake"], size, due, release, order), (), 14)


def assess(z, c, chase):
    seed = z["seed"]
    arms = c["arms"]
    live = {a: Policy() for a in arms}
    heads = {a: FeedbackHead(2, split=a != "pooled_rehearsal") for a in arms}
    totals = {a: Counter() for a in arms}
    held = {}
    examples = []
    witnessed = {}

    def count(a, e, active=True):
        q = totals[a]
        q["executions"] += 1
        q["steps"] += len(e["trace"])
        q[e["role"]] += 1
        if active:
            q["spent_for_learning"] += len(e["trace"])
            q["steps_" + e["role"]] += len(e["trace"])
        if chase:
            chase_check(e)
            return None
        return dispatch_check(z["worlds"][str(e["case"])], e)

    def hold(k):
        groups = {"A_and_B": z["held"]} if chase else z["held"][str(k)]
        held[k] = {}
        for region, role_events in groups.items():
            held[k][region] = {}
            for a, all_e in role_events.items():
                assert len(all_e) == c["held_each"]*(2 if chase else 1)
                for e in all_e:
                    assert e["role"] == "held"
                    assert list(choice(live[a], case(z, e["case"], chase))) == e["programme"]
                    count(a, e, False)
                assert len({e["case"] for e in all_e}) == len(all_e)
                held[k][region][a] = [(e["case"], e["result"]) for e in all_e]

    if not chase:
        hold(0)
    for i, level in enumerate(z["life"]):
        block = level if chase else level["arms"]
        origin, direction = (100*i, 40) if chase else (1000*i, 100)
        roots = tuple(case(z, origin+j, chase) for j in range(c["ordinary"]))
        panel = tuple(case(z, origin+direction+j, chase) for j in range(c["validation"]))
        for a in arms:
            roll = block[a]
            port = Receipts(roll["events"], chase)
            recreated, candidate = rounds(port, roots, panel, live[a], heads[a],
                                          a, Random(seed*65537+i), c)
            assert next(port.stack, None) is None and wire(recreated) == roll
            q = totals[a]
            asked, ordinary = {}, {}
            for j, e in enumerate(roll["events"]):
                if e["event"] == "execution":
                    first = count(a, e)
                    if e["role"] == "ordinary":
                        ordinary[e["case"]] = e["result"]
                        for k in c.get("prequential_step_checkpoints", []):
                            if q["spent_for_learning"] <= k:
                                q[f"ordinary_by_{k}"] += 1
                                q[f"both_by_{k}"] += e["result"] == 3
                        q["ordinary_deadline_or_alive"] += bool(e["result"] & 1)
                        q["ordinary_integrity_or_loot"] += bool(e["result"] & 2)
                        q["ordinary_both"] += e["result"] == 3
                        if first is not None:
                            q["ordinary_first_fault_after_prefix"] += first > 2
                        if a in witnessed:
                            old_cycle, supports = witnessed[a]
                            x = case(z, e["case"], chase)
                            alt = choice(supports, x)
                            if list(alt) != e["programme"]:
                                q["continued_action_depending_on_rehearsal"] += 1
                                examples.append(dict(type="later_action", seed=seed, arm=a,
                                    epoch=i, case=e["case"], adopted_at=old_cycle,
                                    plan=e["programme"], plan_without=alt, actual=e["result"]))
                elif e["event"] == "question":
                    assert list(ordinary) == e["observed"] and e["case"] not in asked
                    in_ordinary = e["case"] in ordinary
                    if e["role"] == "rehearsal":
                        assert not in_ordinary
                    else:
                        assert in_ordinary and ordinary[e["case"]] != 3
                    asked[e["case"]] = e
                elif e["event"] == "real_pair":
                    asked_now = asked[e["case"]]
                    assert e["c"] == ordinary[e["case"]]
                    rel = relation(e["c"], e["t"])
                    q["practice_gain"] += rel == 1
                    q["practice_harm"] += rel == -1
                    q["practice_tradeoff"] += rel == 2
                    if e["role"] == "rehearsal":
                        q["precommit_predicted_nonpositive"] += asked_now["expected_value"] <= 0
                        q["nonpositive_rehearsal_actual_gain"] += asked_now["expected_value"] <= 0 and rel == 1
                        q["unknown_current_response_learned"] += asked_now["row_counts"][e["c"]] == 0
                        q["precommit_gain"] += rel == 1
                    if e["revised"] != e["previous"]:
                        q["scope_created" if e["previous"] is None else (
                            "scope_withdrawn" if e["revised"] is None else "scope_revised")] += 1
                        examples.append(dict(type="gate", seed=seed, arm=a, epoch=i, row=e))
            assert len(ordinary) == c["ordinary"] and len(asked) == roll["practice_count"] <= c["alternatives"]
            receipt = roll["validation"]
            assert len(receipt["rows"]) == c["validation"]
            gains = [v for v in receipt["rows"] if v["t"] is not None and relation(v["c"], v["t"]) == 1]
            losses = [v for v in receipt["rows"] if v["t"] is not None and v["c"] & ~v["t"]]
            keep = bool(gains and not losses)
            assert keep == receipt["kept"]
            q["kept"] += keep
            q["proposal_different_graph"] += candidate != live[a]
            q["proposal_different_action"] += any(v["a"] != v["b"] for v in receipt["rows"])
            q["proposal_any_gain"] += bool(gains)
            q["proposal_any_loss"] += bool(losses)
            q["gain_blocked_by_loss"] += bool(gains and losses)
            q["panel_gain"] += len(gains)
            q["panel_loss"] += len(losses)
            for which in ("without_rehearsal", "without_partition"):
                q[which + "_different"] += sum(v["b"] != v[which] for v in receipt["rows"])
                affected = [v for v in gains if v["b"] != v[which]]
                q[which + "_kept_gain"] += len(affected) if keep else 0
                if keep and affected:
                    examples.append(dict(type=which, seed=seed, arm=a, epoch=i,
                        gains=len(gains), losses=len(losses), rows=affected))
            if keep:
                live[a] = candidate
                if any(v["b"] != v["without_rehearsal"] for v in gains):
                    witnessed[a] = i, restore(roll["without_rehearsal"])
                else:
                    witnessed.pop(a, None)
        if not chase and i+1 in c["held_after"]:
            hold(i+1)
    if chase:
        hold(len(c["regions"]))
    for a in arms:
        assert wire_policy(live[a]) == z["final"][a]
        q = totals[a]
        q["ever_two_sided_pair"] = sum({1, -1} <= {relation(c, t) for _, c, t in rows}
                                      for rows in heads[a].pairs.values())
        if not chase:
            assert all(q[k] == count for k, count in z["totals"][a].items())
    return dict(seed=seed, metrics=totals, held=held, trace_examples=examples)


def wire_policy(p):
    from dataclasses import asdict
    return wire(asdict(p))


def restore(raw):
    from rfl_practice import Rule, Boundary

    def rule(r):
        return Rule(tuple(r["old"]), tuple(r["new"]), Boundary(**r["gate"]) if r["gate"] else None,
                    tuple((tuple(d), tuple(map(tuple, m))) for d, m in r["fits"]), tuple(r["support"]))
    return Policy(tuple(tuple(map(rule, lay)) for lay in raw["layers"]))


def read(path, chase):
    begin = json.loads((path / "start.json").read_bytes())
    native = json.loads((path / "exit.json").read_bytes())
    assert native["code"] == 0 and native["optimiser_updates"] == 0
    assert all(digest(REPO / f) == h for f, h in begin["inputs"].items())
    contract = begin["contract"]
    directory = path if chase else path / "data"
    assert {p.name for p in directory.glob("*.json.gz")} == {
        f"{seed}.json.gz" for seed in contract["seeds"]}
    life = []
    counts = {a: Counter() for a in contract["arms"]}
    for seed in contract["seeds"]:
        with gzip.open(directory / f"{seed}.json.gz", "rt", encoding="utf8") as file:
            obj = json.load(file)
        assert obj["seed"] == seed
        report = assess(obj, contract, chase)
        life.append(report)
        for a, q in report["metrics"].items():
            counts[a].update(q)
    if chase:
        assert sum(q["steps"] for q in counts.values()) == native["steps"]
    else:
        assert all(counts[a][k] == val for a, m in native["totals"].items() for k, val in m.items())
    return dict(native=native, metrics=counts, lives=life)


if __name__ == "__main__":
    out = HERE / "readout1"
    out.mkdir()
    main = read(HERE / "run1", False)
    chase = read(HERE / "chase1", True)
    jsonfile(out / "summary.json", dict(dispatch=main, chase=chase))
    print(json.dumps(dict(dispatch=main["metrics"], chase=chase["metrics"]), indent=2))
