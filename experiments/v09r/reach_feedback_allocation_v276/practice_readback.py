"""Read the paid feedback's effect on proposals, without executing alternative courses."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json

from run import A, read, restore, origins, canon
from reach import receive, plan

HERE = Path(__file__).resolve().parent


def deep_paths(search, answers, stat):
    nodes, root_count = search["nodes"], search["roots"]
    chosen = {q["index"] for q in answers if q["target"]}
    parent = {e["child"]: e["parent"] for e in search["edges"]}
    edges = {e["child"]: e for e in search["edges"]}
    usable, asked, example = set(), set(), None
    for hit in search["hit"]:
        node = nodes[hit]
        if hit < root_count:
            continue
        stat[f"hit_at_depth_{node['depth']}"] += 1
        stat[f"asked_at_depth_{node['depth']}"] += hit in chosen
        path = []
        k = hit
        while k >= root_count:
            path.append(k)
            k = parent[k]
        path.reverse()
        assert k == node["root"] and len(path) == node["depth"]
        assert not any(nodes[k]["goal"] for k in path[:-1])
        usable.update(path[:-1])
        if hit in chosen:
            asked.update(path[:-1])
            if example is None and len(path) > 1:
                example = dict(
                    root_task=nodes[k]["raw"]["id"], result_task=node["raw"]["id"],
                    edges=[dict(from_node=parent[x], to=x, action=edges[x]["action"],
                                direct_target=nodes[x]["goal"]) for x in path],
                    paired_outcomes=next(q["fact"]["delta"] for q in answers if q["index"] == hit),
                )
    stat["paid_prefix_edges_before_later_hit"] += len(usable)
    stat["paid_prefix_edges_before_later_answered_hit"] += len(asked)
    return example


def feed(agent, receipt, results):
    return receive(agent, receipt["id"], receipt["cycle"],
                   dict(point=dict(atoms=receipt["atoms"])), results)


def change_cases(cycle, arm):
    rows = []
    for trial in cycle["validation"]["actual"]:
        rs = trial["results"]
        old, new = rs[arm + "/current"], rs[arm + "/candidate"]
        if old["req"] != new["req"]:
            rows.append(dict(task=trial["task"], compared=[old["req"], new["req"]],
                             plans=[old["chosen"], new["chosen"]],
                             steps=[old["steps"], new["steps"]],
                             first_actions=[r["suffix"][0][0] if r["suffix"] else None for r in (old, new)]))
    return rows


def main():
    meta = json.loads((HERE / "run1/start.json").read_bytes())
    ancestry = [read(Path(path)) for path, _, _ in meta["cohort"]]
    source = {(r["seed"], r["cycle"]): r for r in origins()}
    roles = {m: Counter() for m in A}
    examples, influence = {}, []
    for f in sorted((HERE / "run1/data").glob("*.gz")):
        z = read(f)
        src = ancestry[z["case_index"]]
        origin = src["origin"]
        original = source[origin["seed"], origin["cycle"]]
        agents = {m: restore(original, z["source_round"], src)[0] for m in A}
        for c in z["life"]:
            for m in A:
                a, met = agents[m], roles[m]
                r = c["practice"][m]
                ex = deep_paths(r["search"], r["feedback"], met)
                trace = dict(seed=z["seed"], cycle=c["cycle"], layout=c["layout"], method=m)
                if ex is not None and m not in examples:
                    examples[m] = dict(**trace, **ex)
                was_local = c["draft"][m]["kind"] == "local evidence"
                target_receipts = {q["id"] for q in r["feedback"] if q["target"] and q["id"].startswith("edge/")}
                blank = deepcopy(a) if was_local and c["kept"][m] else None
                leave_out = deepcopy(a) if was_local and target_receipts else None
                for q in r["feedback"]:
                    vals = [x["req"] for x in q["played"]]
                    fact, new = feed(a, q["fact"], vals)
                    assert canon(fact) == q["fact"] and canon(new) == q["opened"]
                    if leave_out is not None and q["id"] not in target_receipts:
                        feed(leave_out, fact, vals)
                h, kind = a.draft(c["epoch"])
                pid = a.policy(h).id
                assert canon(h) == c["draft"][m]["rule"] and kind == c["draft"][m]["kind"]
                assert pid == c["draft"][m]["policy"]["id"]
                if blank is not None:
                    bh, bk = blank.draft(c["epoch"])
                    changed = pid != blank.policy(bh).id
                    met["kept_local"] += 1
                    met["kept_local_changed_without_this_practice"] += changed
                    if changed:
                        influence.append(dict(**trace, removed="all actual practice answers this cycle",
                                              kept=True, nomination=canon(h), alternate=canon(bh),
                                              confirmation=change_cases(c, m)))
                if leave_out is not None:
                    ah, _ = leave_out.draft(c["epoch"])
                    changed = pid != leave_out.policy(ah).id
                    met["local_with_reached_answers"] += 1
                    met["local_changed_without_reached_answers"] += changed
                    met["kept_local_with_reached_answers"] += c["kept"][m]
                    met["kept_local_changed_without_reached_answers"] += changed and c["kept"][m]
                    if changed:
                        influence.append(dict(**trace, removed=sorted(target_receipts), kept=c["kept"][m],
                                              nomination=canon(h), alternate=canon(ah),
                                              confirmation=change_cases(c, m) if pid != c["before"][m]["id"] else []))
                by_id = {t["task"]: t["results"] for t in c["validation"]["actual"]}
                for q in c["validation"]["feedback"][m]:
                    saved = q["fact"]
                    row = by_id[saved["id"].split("/", 2)[2]]
                    x, y = row[m + "/current"], row[m + "/candidate"]
                    paired = plan(x["chosen"]), plan(y["chosen"])
                    assert paired in (a.pair, a.pair[::-1])
                    if paired != a.pair:
                        x, y = y, x
                    fact, new = feed(a, saved, [x["req"], y["req"]])
                    assert canon(fact) == saved and canon(new) == q["opened"]
    out = dict(native_calls=0, roles=roles, deep_examples=examples, receipt_influence=influence,
               limitation="Hold all recorded non-omitted answers and the real pre-round learner fixed. "
               "An omitted-answer reconstruction shows immediate inference, not a rerun of acquisition "
               "or of the alternate nomination. Deep prefix edges were actually traversed; only their "
               "recorded continuation is known, and nothing is inferred for untried branches.")
    with (HERE / "analysis1/practice_readback.json").open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
    print(json.dumps(dict(roles=roles, deep_examples=examples, changes=len(influence)), indent=2))


if __name__ == "__main__":
    main()
