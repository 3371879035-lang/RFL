"""What went wrong when an apparently supported composition was tried whole?"""
from collections import Counter, defaultdict
import gzip
import json

from run_292 import HERE, write
from review import policy


def read(seed):
    with gzip.open(HERE/"run1/data"/f"{seed}.json.gz", "rt", encoding="utf8") as f:
        return json.load(f)


def activated(program, trace):
    anchor = policy(program["anchor"])
    applied = 0
    for m in program["moves"]:
        t = m["tick"]
        if t >= len(trace):
            break
        s = trace[t]["at"]
        if anchor.action(t, s["x"], s["base"]) != m["before"]:
            break
        assert s["action"] == m["after"] != m["before"]
        applied += 1
    return applied


def compare(old, new):
    return "same" if old==new else "lost_a_goal" if old & ~new else "strict_gain"


def main():
    summary = json.loads((HERE/"analysis1/summary.json").read_bytes())
    roles = ("uniform_locus", "feedback_locus")
    statistics = {a: defaultdict(Counter) for a in roles}
    losses = []
    for seed in (r["seed"] for r in summary["seeds"] if r["admitted"]):
        z = read(seed)
        all_runs = {(r["arm"],r["role"],r["case"]):r for r in z["events"] if r["kind"]=="run"}
        for w in (e for e in z["events"] if e["kind"]=="whole_candidates" and e["arm"] in roles):
            a = w["arm"]
            for k, p in w["programs"].items():
                if len(p.get("moves", []))!=2:
                    continue
                for (u,role,root), r in all_runs.items():
                    if (u,role)!=(a,"whole_"+k):
                        continue
                    old = all_runs[a,"whole_current",root]
                    n = activated(p,r["trace"])
                    change = compare(old["result"],r["result"])
                    statistics[a][n][change] += 1
                    if n==0:
                        assert r["trace"]==old["trace"] and change=="same"
                    if change=="lost_a_goal":
                        losses.append(dict(seed=seed,arm=a,case=root,n_fired=n,
                                           current=old["result"],composed=r["result"],program=p["moves"]))
    for a, tags in statistics.items():
        assert sum(sum(r.values()) for r in tags.values())==summary["totals"][a]["full_candidates_2"]*8
    write(HERE/"analysis1/scope_diagnosis.json", dict(scope=dict(statistics), losses=losses))


if __name__ == "__main__":
    main()
