"""Summarize where the real delayed-receipt -> whole-change chain ends."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import gzip
import json

HERE = Path(__file__).resolve().parent
folder = HERE / "analysis1"
summary = json.loads((folder / "summary.json").read_bytes())
funnel, first, route_case, new_case = Counter(), {}, None, None
for term in ("directional", "structural", "structural_deep"):
    counts, paired = Counter(), []
    for row in summary["practice_cost_to_first"]:
        i, d = (row["first"][m].get(term) for m in ("immediate", "delayed"))
        if i is not None and d is not None:
            paired.append((i, d))
            key = "both_same" if i == d else "immediate_earlier" if i < d else "delayed_earlier"
        else:
            key = "neither" if i is None and d is None else "immediate_only" if d is None else "delayed_only"
        counts[key] += 1
    first[term] = dict(counts=counts, median_both=list(map(median, zip(*paired))) if paired else None)

for f in sorted((HERE / "run1/data").glob("*.gz")):
    z = json.loads(gzip.decompress(f.read_bytes()))
    ancestry, tested, proposed = defaultdict(dict), {}, {}
    for c in z["life"]:
        r = c["practice"]["delayed"]
        s = r["search"]
        affected, changed_questions, asked = set(), set(), set()
        links = {e["child"]: e for e in s["edges"]}
        nodes = s["nodes"]
        answers = iter(r["feedback"])
        q = next(answers, None)

        def add_answer(row):
            for v in row["credits"]:
                edge = links[v["child"]]
                before = nodes[edge["parent"]]
                key = tuple(before["context"]), edge["action"]
                origin = c["epoch"], nodes[before["root"]]["raw"]["id"]
                old = ancestry[key].get(origin)
                if old is None or v["credit"] > old["credit"]["credit"]:
                    ancestry[key][origin] = dict(cycle=c["cycle"], task=row["id"], credit=v,
                                               actual_pair=[p["req"] for p in row["played"]],
                                               discrimination=row["discrimination"])

        for step, e in enumerate(s["edges"]):
            while q is not None and q["paid_at_question"] <= step:
                add_answer(q)
                q = next(answers, None)
            changed = [e["parent"], e["action"]] != e["without_delay"]
            if changed or e["parent"] in affected:
                affected.add(e["child"])
            if changed and route_case is None and e["delayed_roots"] == 1:
                n = nodes[e["parent"]]
                prior = ancestry[tuple(n["context"]), e["action"]]
                source, = prior.values()
                if source["discrimination"]["structural"]:
                    assert e["bonus"] == source["credit"]["credit"] / 2
                    route_case = dict(seed=z["seed"], prior_actual_receipt=source, next_actual_cycle=c["cycle"],
                                      next_actual_scene=n["raw"]["id"], edge=e,
                                      arrived_immediately=nodes[e["child"]]["goal"])
        while q is not None:
            add_answer(q)
            q = next(answers, None)
        exact = set()
        eligible, in_menu = set(), set()
        for i in affected:
            n = nodes[i]
            key = ("terminal" if n["raw"]["complete"] else
                   "not_activated" if n["raw"]["point"] is None else
                   "different_pair" if not n["context"][0] else "same_pair")
            funnel[key] += 1
            if key == "same_pair":
                exact.add(i)
        for q in r["feedback"]:
            for i in exact - asked:
                if i < s["roots"] + q["paid_at_question"]:
                    eligible.add(i)
                    if nodes[i]["raw"]["id"] in q["ready"]:
                        in_menu.add(i)
            i = q["index"]
            asked.add(i)
            if i in affected:
                changed_questions.add(q["id"])
                funnel.update(asked=1, directional=q["fact"]["y"] != 1,
                              structural=q["discrimination"]["structural"])
            recv = q["opened"]
            for h in recv["new_support"]:
                tested.setdefault(json.dumps(h), dict(cycle=c["cycle"], receipt=q["fact"]["id"],
                                                     outcomes=[r["req"] for r in q["played"]]))
            if opened := recv["opened"]:
                for h in opened["children"]:
                    proposed.setdefault(json.dumps(h), dict(cycle=c["cycle"], pair=opened["pair"],
                                                            outcomes=[r["req"] for r in q["played"]]))
        funnel.update(eligible_for_question=len(eligible), admitted_to_menu=len(in_menu))
        h = json.dumps(c["draft"]["delayed"]["rule"])
        if new_case is None and c["kept"]["delayed"] and h in proposed and h in tested:
            comparison = []
            for p in c["validation"]["actual"]:
                a, b = (p["results"][f"delayed/{i}"] for i in ("current", "candidate"))
                if a["req"] != b["req"]:
                    comparison.append(dict(task=p["task"], actions=[a["chosen"], b["chosen"]],
                                           paired_outcomes=[a["req"], b["req"]]))
            new_case = dict(seed=z["seed"], cycle=c["cycle"], born=proposed[h], support=tested[h],
                            whole_confirmation=comparison, kept=True, candidate=json.loads(h),
                            actual_changed_route_answers_this_cycle=sorted(changed_questions))

data = dict(affected_frontier=funnel, first=first, delayed_receipt_case=route_case, new_structure_case=new_case,
            limit="A lineage contains a different decision on the same observed frontier. "
            "Not a claim about which nodes or outcomes are possible on an unexecuted route.")
with (folder / "explanation.json").open("x", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
print(json.dumps(data, indent=2, ensure_ascii=False))
