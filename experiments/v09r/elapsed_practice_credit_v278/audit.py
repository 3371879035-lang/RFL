"""Check route/answer chronology and the whole-action loop without rerunning the environment."""
from collections import Counter, defaultdict
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json

from run import C, K, ARMS, DELAY, Target, Context, canon, dlt, nested, origins, plan, read, receive, restore, sha

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("v274_stored_truth", K.V274 / "audit.py")
truth = module_from_spec(spec)
spec.loader.exec_module(truth)


def check_result(raw, row, actor):
    point = raw["point"]
    nominal = truth.read_policy(actor.state(), point["atoms"]) if point else None
    chosen = plan(row["chosen"]) if row["chosen"] is not None else None
    assert chosen == nominal and row["actor"] == actor.id and row["steps"] == len(row["suffix"])
    trace = raw["prefix"] + row["suffix"]
    truth.R.physical(trace, C["horizon"])
    assert row["req"] == [not trace[-1][-2], any(e[3] for e in trace)]


def effects(m, before, after):
    v = dlt(before["req"], after["req"])
    m.update(tasks=1, changed_plan=before["chosen"] != after["chosen"],
             fix=1 in v and -1 not in v, harm=-1 in v,
             both=sum(after["req"]) == 2)


def practice(c, m, a, target, one, more, stats, cost, first, evidence):
    s = c["practice"][m]["search"]
    q = c["practice"][m]["feedback"]
    nodes, ns = s["nodes"], s["roots"]
    root_raw = [r for r in c["capture"]["searches"] if r["point"] is not None]
    ctx = Context(target)
    assert len(root_raw) == ns and len(nodes) == ns + s["steps"]
    assert s["steps"] == len(s["edges"]) <= C["edge_budget"]
    pending, asked, affected, edge_into = [], set(), set(), {}
    paid, awaiting = Counter(), Counter()
    seen_cost = cost + sum(x["steps"] for k in ("ordinary", "searches") for x in c["capture"][k])

    def enter(i, r, depth):
        n = nodes[i]
        assert (n["index"], n["root"], n["depth"]) == (i, r, depth)
        assert n["goal"] == target(n["raw"]) and n["context"] == canon(ctx(n["reading"]))
        assert n["distance"] == target.dist(n["reading"])
        if n["raw"]["point"]:
            assert n["raw"]["point"]["atoms"] == n["reading"]
        if n["goal"] or n["raw"]["complete"] or depth == C["depth"]:
            assert not n["moves"]
        else:
            assert n["moves"] and sorted(set(n["moves"])) == n["moves"]
        awaiting[r] += n["goal"]
        pending.extend((i, b) for b in n["moves"])

    for i, raw in enumerate(root_raw):
        assert nodes[i]["raw"] == raw
        enter(i, i, 0)

    def rate(pair):
        i, action = pair
        n = nodes[i]
        key = tuple(n["context"]), action
        observed = one.get(key, {})
        direct = (1 + sum(k / v for k, v in observed.values())) / (2 + len(observed))
        secondary = more.get(key, {}) if m == DELAY else {}
        b = sum(secondary.values()) / (1 + len(secondary))
        index = n["root"]
        attention = paid[index] + int(awaiting[index] > 0)
        d = (1 + n["distance"]) * (1 + attention)
        tie = n["depth"], i, action
        return (-round(direct / d, 12), tie), (-round((direct + (1 - direct) * b) / d, 12), tie), (
            direct, len(observed), b, len(secondary), attention
        )

    step, nq = 0, 0
    for j in range(C["max_pairs"]):
        cap = C["edge_budget"] * (j + 1) // C["max_pairs"]
        while pending and step < cap:
            prices = {p: rate(p) for p in pending}
            immediate = min(prices, key=lambda p: prices[p][0])
            chosen = min(prices, key=lambda p: prices[p][1])
            pending.remove(chosen)
            i, action = chosen
            k = ns + step
            p, nr, b, nb, load = prices[chosen][2]
            e = s["edges"][step]
            assert e == dict(parent=i, child=k, action=action, without_delay=list(immediate),
                             p1=p, immediate_roots=nr, bonus=b, delayed_roots=nb, attention=load)
            par, ch = nodes[i], nodes[k]
            u, v = par["raw"], ch["raw"]
            assert v["id"] == f"edge/{step}" and v["map"] == u["map"] and v["phase"] == u["phase"]
            assert v["prefix"][:-1] == u["prefix"] and v["prefix"][-1][0] == action
            assert len(v["prefix"]) == v["at"] == u["at"] + 1
            enter(k, par["root"], par["depth"] + 1)
            root_id = c["epoch"], root_raw[par["root"]]["id"]
            previous = one[tuple(par["context"]), action]
            yes, n = previous.get(root_id, (0, 0))
            previous[root_id] = yes + ch["goal"], n + 1
            if i in affected or chosen != immediate:
                affected.add(k)
            stats.update(changed_by_delayed_receipt=chosen != immediate,
                         consulted_previous_delayed_roots=nb > 0)
            edge_into[k] = e
            step += 1
            seen_cost += 1
        ready = [n for n in nodes[:ns + step] if n["index"] not in asked and a.relevant(n["raw"])]
        if not ready:
            continue
        menu = [n for n in ready if n["goal"]] or ready
        v = q[nq]
        nq += 1
        u, info = a.ask([n["raw"] for n in menu], True)
        chosen = menu[u]
        i, root = chosen["index"], chosen["root"]
        raw = chosen["raw"]
        assert [n["raw"]["id"] for n in menu] == v["ready"] and canon(info) == v["information"]
        assert (i, root, j, step, raw["id"], chosen["goal"]) == (
            v["index"], v["root"], v["block"], v["paid_at_question"], v["id"], v["target"])
        for r, policy in zip(v["played"], (a.D, a.O), strict=True):
            check_result(raw, r, policy)
        y = v["fact"]["y"]
        joint = [0., 0.]
        marginal = [0., 0.]
        for h, n, _, w in a.table():
            side = int(truth.scope(h, raw["point"]["atoms"]))
            marginal[side] += w
            joint[side] += w * (1 + n[side][y]) / (3 + sum(n[side]))
        row, opened = receive(a, f'practice/{c["epoch"]}/{raw["id"]}', c["epoch"], raw,
                              [r["req"] for r in v["played"]])
        assert canon(row) == v["fact"] and canon(opened) == v["opened"]
        structural = bool(opened["opened"] or opened["new_support"])
        actual = v["discrimination"]
        for value, expected in ((actual["prior"], marginal[1]), (actual["with_result"], joint[1] / sum(joint)),
                                (actual["observation_probability"], sum(joint))):
            assert abs(value - expected) < 1e-12
        assert structural == actual["structural"]
        assert abs(actual["usefulness"] - max(abs(actual["with_result"] - actual["prior"]), structural)) < 1e-12
        marks = []
        if m == DELAY and i in edge_into:
            node = edge_into[i]["parent"]
            gap = 1
            while node in edge_into:
                e = edge_into[node]
                key = tuple(nodes[e["parent"]]["context"]), e["action"]
                opening = more[key]
                identity = c["epoch"], root_raw[root]["id"]
                was = opening.get(identity)
                val = actual["usefulness"] / (1 + gap)
                new = max(was if was is not None else 0., val)
                opening[identity] = new
                marks.append(dict(child=node, more_steps=gap, credit=val, previous=was, kept=new))
                node = e["parent"]
                gap += 1
        assert marks == v["credits"]
        asked.add(i)
        paid[root] += 1
        awaiting[root] -= chosen["goal"]
        seen_cost += sum(r["steps"] for r in v["played"])
        depth = chosen["depth"]
        stats.update(paid_questions=1, target_questions=chosen["goal"], deep_questions=depth >= 2,
                     directional=int(y != 1), directional_deep=y != 1 and depth >= 2,
                     opened=int(bool(opened["opened"])), supported=int(bool(opened["new_support"])),
                     structural=structural, structural_deep=structural and depth >= 2,
                     inherited_answer=i in affected, inherited_structural=i in affected and structural,
                     paid_delayed_links=len(marks), positive_delayed_links=sum(x["credit"] > 0 for x in marks))
        for name, event in (("directional", y != 1), ("structural", structural),
                            ("structural_deep", structural and depth >= 2)):
            if event:
                first.setdefault(name, seen_cost)
        if i in affected:
            evidence.add(raw["id"])
    assert nq == len(q) and step == s["steps"]
    assert s["hit"] == [n["index"] for n in nodes if n["goal"]]
    stats.update(new_roots=len({nodes[i]["root"] for i in s["hit"] if i >= ns}),
                 actual_reach=s["steps"])
    return seen_cost


def omitted_draft(old, answers, omit, t):
    for q in answers:
        if q["id"] not in omit:
            fact = q["fact"]
            on = dict(point=dict(atoms=fact["atoms"]))
            receive(old, fact["id"], t, on, [r["req"] for r in q["played"]])
    h, kind = old.draft(t)
    return old.policy(h).id, canon(h), kind


def verify_case(z, src, ancestry, roles, held_panel, samples):
    agents, current = {}, {}
    for m in ARMS:
        agents[m], h0, current[m] = restore(src, z["source_round"], ancestry)
    parent, proposal = agents[DELAY].policy(h0[1]), agents[DELAY].policy(h0)
    assert canon(h0) == z["initial_h"] and canon(agents[DELAY].pair) == z["fixed_pair"]
    instant = {m: defaultdict(dict) for m in ARMS}
    delayed = defaultdict(dict)
    first = {m: {} for m in ARMS}
    cost = {m: 0 for m in ARMS}
    for c in z["life"]:
        assert c["before"] == canon({m: p.state() for m, p in current.items()})
        new, refs, changes_by_answer, propagated = {}, {}, {}, {}
        for m, a in agents.items():
            prior = deepcopy(a) if m == DELAY else None
            t = c["epoch"]
            receipt_ids = set()
            cost[m] = practice(c, m, a, Target(a, parent, proposal, a.rows), instant[m], delayed,
                               roles[m], cost[m], first[m], receipt_ids)
            h, kind = a.draft(t)
            new[m] = p = a.policy(h)
            refs[m] = a.policy(h[1]) if h and nested(h) else current[m]
            assert c["draft"][m] == canon(dict(policy=p.state(), rule=h, kind=kind))
            affected = p.id != current[m].id
            roles[m].update(proposed_actual_change=affected, local_nomination=kind == "local evidence")
            if prior is not None and receipt_ids:
                change = omitted_draft(prior, c["practice"][m]["feedback"], receipt_ids, t)
                roles[m]["rounds_with_answer_along_changed_route"] += 1
                if change[0] != p.id:
                    changes_by_answer[m] = change
                    propagated[m] = sorted(receipt_ids)
                    roles[m]["nomination_changes_without_route_answers"] += 1
        v = c["validation"]
        ordinary = v["capture"]["ordinary"]
        avail = list(v["capture"]["searches"])
        if v["search"]:
            avail += [k["raw"] for k in v["search"]["nodes"] if k["index"] >= v["search"]["roots"]]
        subjects = {raw["id"]: raw for raw in ordinary + avail}
        assert [q["task"] for q in v["actual"]][:len(ordinary)] == [r["id"] for r in ordinary]
        actors = {m + "/current": p for m, p in current.items()}
        actors.update(original_hypothesis=proposal, original_parent=parent)
        for m, p in new.items():
            if p.id != current[m].id:
                actors[m + "/candidate"] = p
                if refs[m].id != current[m].id:
                    actors[m + "/parent"] = refs[m]
        delta = {m: [] for m in ARMS}
        observed = {m: [] for m in ARMS}
        performed = {m: [] for m in ARMS}
        for pair in v["actual"]:
            raw = subjects[pair["task"]]
            rows = pair["results"]
            assert set(rows) == set(actors)
            for k, p in actors.items():
                check_result(raw, rows[k], p)
            for m, a in agents.items():
                cand = m + "/candidate"
                if cand not in rows:
                    continue
                u, p = rows[m + "/current"], rows[cand]
                effect = dlt(u["req"], p["req"])
                delta[m] += effect
                roles[m].update(whole_actual_pairs=1, whole_feedback_no_activation=raw["point"] is None,
                                whole_fix=1 in effect and -1 not in effect, whole_harm=-1 in effect,
                                whole_acted_differently=u["chosen"] != p["chosen"])
                if u["chosen"] != p["chosen"] or any(effect):
                    performed[m].append(dict(task=pair["task"], programs=[u["chosen"], p["chosen"]],
                                             outcomes=[u["req"], p["req"]], steps=[u["steps"], p["steps"]]))
                if a.relevant(raw):
                    follows = plan(u["chosen"]), plan(p["chosen"])
                    if follows in (a.pair, a.pair[::-1]):
                        x, y = (u, p) if follows == a.pair else (p, u)
                        f, e = receive(a, f'validation/{c["epoch"]}/{raw["id"]}', c["epoch"], raw,
                                       [x["req"], y["req"]])
                        observed[m].append(dict(fact=f, opened=e))
        for m in ARMS:
            kept = 1 in delta[m] and -1 not in delta[m]
            assert c["kept"][m] == kept and v["feedback"][m] == canon(observed[m])
            roles[m].update(kept=kept, kept_local=kept and c["draft"][m]["kind"] == "local evidence",
                            kept_after_changed_route_answer=kept and m in changes_by_answer)
            if m in changes_by_answer:
                samples.append(dict(seed=z["seed"], cycle=c["cycle"], layout=c["layout"], method=m,
                                    omitted=propagated[m], actual_draft=c["draft"][m]["rule"],
                                    without_receipts=changes_by_answer[m][1], kept=kept, whole_trials=performed[m]))
            if kept:
                current[m] = new[m]
        assert c["after"] == canon({m: p.state() for m, p in current.items()})
    assert z["final"] == canon({m: p.state() for m, p in current.items()})
    for phase, c in z["held"].items():
        raw = {r["id"]: (r, kind) for k, kind in (("ordinary", "ordinary"), ("searches", "focal")) for r in c["capture"][k]}
        for row in c["played"]:
            r, kind = raw[row["task"]]
            actors = {**current, "original_hypothesis": proposal, "original_parent": parent}
            assert set(row["results"]) == set(actors)
            for k, p in actors.items():
                check_result(r, row["results"][k], p)
            effects(held_panel[phase + "_" + kind], *(row["results"][m] for m in ARMS))
    return dict(seed=z["seed"], first=first, all_acquisition_steps=cost)


def main():
    d = HERE / "run1"
    meta = json.loads((d / "start.json").read_bytes())
    native = json.loads((d / "native.json").read_bytes())
    assert native["exit"] == native["optimizer_steps"] == 0
    assert native["inputs"] == len(meta["pins"]) and all(sha(p) == h for p, h in meta["pins"].items())
    sources = {(x["seed"], x["cycle"]): x for x in origins()}
    ancestry = [read(Path(p)) for p, _, _ in meta["cohort"]]
    roles = {m: Counter() for m in ARMS}
    held, samples, cost, totals = defaultdict(Counter), [], [], Counter()
    for p in sorted((d / "data").glob("*.gz")):
        z = read(p)
        a = ancestry[z["case_index"]]
        source = a["origin"]
        assert a["seed"] == z["source_v274"]
        cost.append(verify_case(z, sources[source["seed"], source["cycle"]], a, roles, held, samples))
        totals.update(K.tally(z))
    assert dict(totals) == native["counts"] and len(cost) == C["replicates"] * len(ancestry)
    out = dict(native=native, roles=roles, held_delayed_vs_immediate=held,
               practice_cost_to_first=cost, changed_hypotheses=samples, new_environment_calls=0,
               cost_definition="Shared practice root acquisition per arm + actual reach and both true suffixes. "
               "Whole confirmation and held are additionally counted in native, not in this cost-to-first measure.",
               readback_limit="Omit selected actual answers holding other received facts fixed. Never run a second physical trajectory.")
    folder = HERE / "analysis1"
    folder.mkdir()
    with (folder / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(json.dumps(dict(native=native, roles=roles, held=held, changed_hypotheses=len(samples)), indent=2))


if __name__ == "__main__":
    main()
