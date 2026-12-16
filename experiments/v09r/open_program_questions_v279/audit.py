"""Stored-only replay of where a real program question came from and what survived full execution."""
from collections import Counter, defaultdict
from copy import copy
from importlib.util import module_from_spec, spec_from_file_location
from math import log
from pathlib import Path
from random import Random
import json

from run import (HERE, ARMS, FIXED, ORDINARY, SELF, H, P, Feedback, C, Live, canon, choose_question,
                 delta, identifier, inherited_words, origins, prog, read, restore, sha, tally)

spec = spec_from_file_location("truth279", P.K.V274 / "audit.py")
truth = module_from_spec(spec)
spec.loader.exec_module(truth)
R = truth.R


def check(raw, result, actor, word=None):
    point = raw["point"]
    intended = word if word is not None else actor.at(point) if point else None
    actual = prog(result["chosen"]) if result["chosen"] is not None else None
    who = identifier(("v279/probe", actor.id, word)) if word is not None else actor.id
    assert raw["at"] == raw["steps"] == len(raw["prefix"])
    assert result["actor"] == who and intended == actual and result["steps"] == len(result["suffix"])
    if point:
        image = point["public"]
        assert point["atoms"][10:] == R.values(image) and point["atoms"][130] == raw["at"]
        assert not raw["complete"] and raw["desired"] <= raw["at"]
    else:
        assert raw["complete"] and not result["suffix"]
    path = raw["prefix"] + result["suffix"]
    R.physical(path, H)
    assert result["req"] == [not path[-1][-2], any(r[3] for r in path)]
    for t, k, page in result["slots"]:
        assert result["suffix"][t][0] == (page % 8 + k % 8) % 8 + 8 * (k // 8)
    if actual:
        want = list(actual[0][:result["steps"]])
        assert [v[1] for v in result["slots"] if v[0] < len(want)] == want


def identity(q):
    return q[0][0]["id"], q[0][3]


def stats_rule(s, raw, before, after, fixed):
    d = delta(before["req"], after["req"])
    s.update(whole_pairs=1, physical_change=before["chosen"] != after["chosen"],
             fix=1 in d and -1 not in d, harm=-1 in d)
    if 1 in d and -1 not in d and raw["point"] and after["chosen"] != before["chosen"]:
        b = prog(after["chosen"])
        return b not in fixed and b[0] not in {x[0] for x in fixed}
    return False


def review(z, archive, source, st, panel, samples):
    old, _, inherited = restore(source, z["start"], archive)
    fixed = tuple(map(prog, z["fixed"]))
    seedwords = inherited_words(archive, z["start"])
    assert fixed == old.pair and canon(seedwords) == z["inherited_fragments"]
    model = {m: Feedback(fixed, seedwords) for m in ARMS}
    live = {m: Live(inherited) for m in ARMS}
    rng = Random(z["seed"])
    lived_cost = {m: 0 for m in ARMS}
    first_novel = {m: None for m in ARMS}
    for epoch, c in enumerate(z["cycles"]):
        assert epoch == c["cycle"]
        roots = {r["id"]: r for r in c["roots"]}
        verify = {r["id"]: r for r in c["validation_roots"]}
        assert not roots.keys() & verify.keys() and all(r["copy_seed"] == z["seed"] for r in (*roots.values(), *verify.values()))
        pool = [(r, None) for r in roots.values()]
        for m, lab in model.items():
            role = st[m]
            a = c["arms"][m]
            cur = live[m]
            assert canon(cur.state()) == a["current"]
            p = a["practice"]
            taken = set()
            assert set(roots) == set(p["ordinary"])
            lived_cost[m] += sum(r["steps"] for r in roots.values())
            for k, raw in roots.items():
                actual = p["ordinary"][k]
                check(raw, actual, cur)
                awake = raw["point"] is not None
                lived_cost[m] += actual["steps"]
                role.update(ordinary=1, ordinary_success=all(actual["req"]), available=awake,
                            ordinary_failure_cannot_ask=not awake and not all(actual["req"]))
                lab.archive_ordinary(raw["point"]["public"] if awake else None, actual, f"ordinary/{k}")
            for x in p["questions"]:
                got = choose_question(lab, m, pool, p["ordinary"], taken, rng)
                (raw, _, u, v, prov), pf, opportunities, choice = got
                k = raw["id"]
                assert (k, opportunities, choice) == (x["task"], x["options"], x["choice"])
                assert canon(prov) == x["how"] and canon(pf) == x["forecast"]
                assert k not in taken and not all(p["ordinary"][k]["req"])
                cold_different = gate_different = False
                if m != ORDINARY:
                    cold = Feedback(fixed, lab.fragments)
                    flat = choose_question(cold, m, pool, p["ordinary"], taken, rng)
                    plain = copy(lab)
                    plain.gates = {}
                    common = choose_question(plain, m, pool, p["ordinary"], taken, rng)
                    cold_different = identity(got) != identity(flat)
                    gate_different = identity(got) != identity(common)
                taken.add(k)
                q = x["alternate"]
                check(raw, q, cur, v)
                assert x["unused_word"] == (v[0] not in lab.completed)
                fid = f"practice/{k}"
                r, opened = lab.observe(fid, epoch, raw["point"]["atoms"], u, v,
                                        (p["ordinary"][k]["req"], q["req"]), pf, "practice")
                assert canon(r) == x["fact"] and canon(opened) == x["opened"]
                lab.archive_ordinary(raw["point"]["public"], q, fid)
                new = v not in fixed
                novel = v[0] not in {s[0] for s in fixed}
                used = list(v[0]) == [r[1] for r in q["slots"] if r[0] < len(v[0])]
                lived_cost[m] += q["steps"]
                if first_novel[m] is None and new and novel and used and r["y"] == 2:
                    first_novel[m] = lived_cost[m]
                role.update(questions=1, off_legacy=not raw["point"]["legacy"], beyond_fixed=new,
                            new_word_tried=novel and x["unused_word"] and used,
                            positive_new=new and r["y"] == 2, directional=r["y"] != 1,
                            openings=opened is not None, new_pair_openings=opened is not None and new,
                            choice_uses_facts=cold_different, choice_uses_learned_condition=gate_different)
                if new and opened:
                    samples.append(dict(kind="new_pair_opening", seed=z["seed"], cycle=epoch, mode=m,
                                        prior_is_read_before_result=pf, proof=opened, receipt=r))
            assert len(taken) <= C["questions"]
            if len(taken) < C["questions"]:
                assert not any(raw["point"] and not all(p["ordinary"][key]["req"]) and key not in taken
                               and lab.offers(prog(p["ordinary"][key]["chosen"]), f"ordinary/{key}", m != FIXED)
                               for key, raw in roots.items())
            rules = lab.draft(epoch)
            assert canon(rules) == a["rules"]
            new = cur.add(rules)
            assert canon(new.state()) == a["candidate"]
            v = a["validation"]
            assert set(v["current"]) == set(verify)
            assert set(v["candidate"]) == (set(verify) if new.id != cur.id else set())
            outcome, learned, repairs = [], [], []
            for k, raw in verify.items():
                before = v["current"][k]
                check(raw, before, cur)
                if not v["candidate"]:
                    continue
                after = v["candidate"][k]
                check(raw, after, new)
                outcome += delta(before["req"], after["req"])
                if stats_rule(role, raw, before, after, fixed):
                    repairs.append(dict(task=k, before=before["chosen"], after=after["chosen"],
                                        requirements=[before["req"], after["req"]],
                                        actual_word=[a[1] for a in after["slots"] if a[0] < len(after["chosen"][0])]))
                if raw["point"] is None or before["chosen"] == after["chosen"]:
                    continue
                x = raw["point"]["atoms"]
                u, b = prog(before["chosen"]), prog(after["chosen"])
                pred = lab.forecast(x, u, b, H - raw["at"])
                fid = f"whole/{k}"
                row, next_condition = lab.observe(fid, epoch, x, u, b, (before["req"], after["req"]), pred, "whole")
                learned.append(dict(task=k, fact=row, opened=next_condition, forecast=pred))
                for label, rr in (("before", before), ("after", after)):
                    lab.archive_ordinary(raw["point"]["public"], rr, f"{fid}/{label}")
            kept = 1 in outcome and -1 not in outcome
            assert kept == v["kept"] and canon(learned) == v["learned"] and lab.logs == a["logs_after"]
            role.update(drafts=cur.id != new.id, retained=kept,
                        retained_nonfixed_repairs=kept and bool(repairs),
                        validation_opens=sum(p["opened"] is not None for p in learned))
            if kept:
                live[m] = new
            if kept and repairs:
                samples.append(dict(kind="novel_word_saved", seed=z["seed"], cycle=epoch, mode=m,
                                    rules=a["rules"], actual_repairs=repairs))
    assert canon({m: p.state() for m, p in live.items()}) == z["final"]
    for h in z["held"]:
        raw = h["raw"]
        for m, q in h["actual"].items():
            check(raw, q, live[m])
            p = panel[raw["phase"]][m]
            p.update(tasks=1, both=all(q["req"]),
                     used_nonfixed_word=q["chosen"] is not None and tuple(q["chosen"][0]) not in {s[0] for s in fixed}
                     and bool(q["chosen"][0]))
            for alt in (FIXED, ORDINARY):
                if m == SELF:
                    eff = delta(h["actual"][alt]["req"], q["req"])
                    panel[raw["phase"]]["feedback_vs_"+alt].update(tasks=1,
                        fix=1 in eff and -1 not in eff, harm=-1 in eff)
    return dict(seed=z["seed"], cost_to_first_novel_actual_support=first_novel, acquired_cost=lived_cost)


def main():
    d = HERE / "run1"
    meta, result = [json.loads((d / p).read_bytes()) for p in ("start.json", "native.json")]
    assert result["exit"] == result["optimizer_steps"] == 0
    assert result["inputs"] == len(meta["pins"]) and all(sha(p) == h for p, h in meta["pins"].items())
    ancestry = [read(Path(p)) for p, t, s in meta["cohort"]]
    sources = {(r["seed"], r["cycle"]): r for r in origins()}
    roles = {m: Counter() for m in ARMS}
    panel, aggregate = defaultdict(lambda: defaultdict(Counter)), Counter()
    cost, samples = [], []
    for f in sorted((d / "data").glob("*.gz")):
        z = read(f)
        a = ancestry[z["case"]]
        source = a["origin"]
        cost.append(review(z, a, sources[source["seed"], source["cycle"]], roles, panel, samples))
        aggregate.update(tally(z))
    assert len(cost) == result["counts"]["lives"]
    assert dict(aggregate) == result["counts"] and sum(n for k, n in aggregate.items() if k.endswith("_steps")) == result["steps"]
    out = dict(native=result, roles=roles, holdout=panel, cases=samples, costs=cost,
               inference_limits="Cold and no-gate choices change only the readout on the same logged menu. "
               "No counterfactual task outcome or future trajectory executed. Readback makes no new environment calls.")
    folder = HERE / "analysis1"
    folder.mkdir()
    with (folder / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, allow_nan=False)
    compact = {k: v for k, v in out.items() if k not in ("cases", "costs")}
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
