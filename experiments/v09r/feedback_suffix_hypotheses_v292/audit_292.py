"""Bind timing, investigated alternatives and actual installation to stored receipts."""
from collections import Counter, defaultdict, deque
from dataclasses import asdict
import gzip
import json

from run_292 import HERE, REPO, digest, study
from rfl_sequences import Program
from audit_286 import physical, encode
from review import rr


class TapeSession:
    def __init__(self, row, order, fired, actor, override):
        self.row, self.order = row, order
        self.run = rr(row)
        applied = 0
        for e in self.run.trace:
            p = e.at
            if isinstance(actor, Program):
                expected = actor.anchor.action(p.t, p.x, p.base)
                if applied < len(actor.moves):
                    m = actor.moves[applied]
                    if p.t == m.tick and expected == m.before:
                        expected = m.after
                        applied += 1
            else:
                expected = actor.action(p.t, p.x, p.base)
            if override is not None and override[0] == p.t:
                expected = override[1]
            assert p.action == expected
        fired[id(row)] = applied

    def pause(self, t):
        trace = self.run.trace
        return min(t, len(trace)), trace[t].at if t < len(trace) else None

    def finish(self):
        assert self.order.popleft() is self.row
        return self.run


class Tape:
    def __init__(self, journal, worlds):
        self.order = deque(r for r in journal if r["kind"]=="run")
        self.by_case = defaultdict(deque)
        self.worlds = worlds
        self.fired = {}
        for r in self.order:
            self.by_case[r["case"]].append(r)

    def allocate(self, offset, n, region):
        q = tuple(range(offset, offset+n))
        assert all(str(i) in self.worlds for i in q)
        return q

    def session(self, root, actor, override=None):
        return TapeSession(self.by_case[root].popleft(), self.order, self.fired, actor, override)


def dominates(x, *refs):
    return all(x != y and (x & y) == y for y in refs)


def direction(x, y):
    return "same" if x==y else "first" if dominates(x, y) else "second" if dominates(y, x) else "trade"


def lost_at(r, bit):
    if r["result"] & bit:
        return None
    flag = "missed" if bit==1 else "damaged"
    return next((t for t, s in enumerate(r["trace"]) if s[flag]), len(r["trace"])-1)


def check_choice(proof, roles):
    v = proof["choice"]["profiles"]
    assert {k:[r["result"] for r in rr] for k,rr in roles.items()} == v
    assert {k:sum(len(r["trace"]) for r in rr) for k,rr in roles.items()} == proof["choice"]["steps"]
    assert len({tuple(r["case"] for r in rr) for rr in roles.values()})==1
    pick = proof["choice"]["role"]
    eligible = {a for a, row in v.items() if all((p&q)==q for p,q in zip(row,v["current"],strict=True))
                and row != v["current"]}
    assert eligible==set(proof["choice"]["admissible"])
    assert (not eligible and pick=="current") or pick in eligible


def inspect(z, c):
    seed, arms = z["seed"], c["arms"]
    intro = [e for b in z["startup"] for e in b["record"]["feedback"]["events"]]
    events = z["events"]
    tape = Tape(intro+events, z["worlds"])
    assert encode(study(tape, seed, c)) == {k:x for k,x in z.items() if k!="worlds"}
    assert not tape.order and all(not a for a in tape.by_case.values())
    for r in intro+events:
        if r["kind"] == "run":
            physical(r, z["worlds"][str(r["case"])])

    totals = {a:Counter() for a in arms}
    matches, examples, keeps = Counter(), [], []
    if z["anchor"] is None:
        assert not events
        return dict(seed=seed, admitted=False, totals=totals, match=matches)

    raw, asked, replies = {}, {}, defaultdict(dict)
    profiles = defaultdict(lambda: defaultdict(list))
    on_deck, retained = {}, {}
    probe_roots = set()
    for q in events:
        k = q["kind"]
        a = q.get("arm")
        root = q.get("case")
        if k=="run":
            r = q["role"]
            assert (a,r,root) not in raw
            raw[a,r,root] = q
            if a=="shared":
                if r=="head":
                    matches["head"] += 1
                    matches["head_beats_olds"] += dominates(q["result"], raw[a,"parent",root]["result"],
                                                            raw[a,"ordinary_anchor",root]["result"])
                for u in totals.values():
                    u["total_learning_steps"] += len(q["trace"])
                    if r=="ordinary_anchor":
                        for mark in c["step_landmarks"]:
                            u[f"paired_success_by_{mark}"] += q["result"]==3 and u["total_learning_steps"]<=mark
            else:
                s = totals[a]
                if r!="held":
                    s["total_learning_steps"] += len(q["trace"])
                if r.startswith(("whole_", "recheck_")):
                    stk, role = r.split("_",1)
                    profiles[a,stk][role].append(q)
                    assert root not in probe_roots
                if r in ("ordinary_after","held"):
                    assert root not in probe_roots
                    s[r+"_both"] += q["result"]==3
                    if r=="ordinary_after":
                        for mark in c["step_landmarks"]:
                            s[f"paired_success_by_{mark}"] += q["result"]==3 and s["total_learning_steps"]<=mark
                    current = on_deck[a] if r=="ordinary_after" else retained[a]
                    moves = current.get("moves", [])
                    changed = tape.fired[id(q)]
                    s[r+"_both_moves"] += len(moves)==changed==2
                    s[r+"_some_move"] += bool(changed)
            continue
        if k=="review_bank":
            eligible = set(q["eligible"])
            assert set(q["selected"]) <= eligible and len(q["selected"]) <= c["follow_roots_per_bank"]
            probe_roots.update(q["roots"])
        elif k=="questions":
            assert root not in asked
            c0, p, h = (raw["shared", role, root] for role in ("ordinary_anchor", "parent", "head"))
            t = q["head"]["tick"]
            assert c0["result"]!=3 and p["result"]!=3 and h["result"]!=3
            assert c0["trace"][:t] == p["trace"][:t] == h["trace"][:t]
            v = [r["trace"][t]["at"] for r in (c0,p,h)]
            assert v[0]["x"]==v[1]["x"]==v[2]["x"] and len({s["action"] for s in v})==3
            assert all((a,role,root) not in raw for a in arms for role in ("test_0","test_1"))
            for l in q["options"]:
                g, j = l["goal"], l["tick"]
                assert t < j <= lost_at(h,g) == l["loss_tick"]
                assert any(lost_at(s,g) is not None for s in (c0,p))
                c1, h1 = c0["trace"][j]["at"], h["trace"][j]["at"]
                assert set(l["eligible"]) == set(range(4))-{c1["action"],h1["action"]}
                for source, loss, _ in l["recurrent"]:
                    o = (c0,p)[source]
                    assert j <= loss == lost_at(o,g) and o["trace"][j]["at"]["action"]==h1["action"]
            m = q["proposals"]
            U, F = (m[arm]["reason"]["target"] for arm in ("uniform_locus","feedback_locus"))
            assert U == q["options"][int(q["u"]*len(q["options"]))]
            assert F in q["options"] and F["attention"]==max(x["attention"] for x in q["options"])
            matches["cases"] += 1
            matches["different_ticks"] += F["tick"] != U["tick"]
            matches["different_target_goal"] += F["goal"] != U["goal"]
            matches["different_compiled_pair"] += m["uniform_locus"]["programs"][1]!=m["feedback_locus"]["programs"][1]
            asked[root] = q
        elif k=="answers":
            h = asked[root]
            actuals = [raw["shared", s, root] for s in ("ordinary_anchor","parent","head")]
            refs = [b["result"] for b in actuals]
            rr = [raw[a,"test_"+str(j),root] for j in range(2)]
            y = [b["result"] for b in rr]
            assert refs==q["known"] and y==q["new"]
            proposal = h["proposals"][a]
            out = totals[a]
            for j,(p,ev) in enumerate(zip(proposal["programs"],rr,strict=True)):
                m = p["moves"]
                x = m[-1]
                t = x["tick"]
                prior = actuals[0 if len(m)==1 else 2]
                assert prior["trace"][:t]==ev["trace"][:t]
                v = ev["trace"][t]["at"]
                assert v["action"]==x["after"] and v["x"]==prior["trace"][t]["at"]["x"]
                assert v["action"]!=prior["trace"][t]["at"]["action"]==x["before"]
            out["cases"] += 1
            out["any_new_beats_old"] += any(dominates(i,*refs[:2]) for i in y)
            out["new_complete"] += sum(i==3 for i in y)
            out["either_new_complete"] += 3 in y
            out["new_drops_prior_goal"] += sum(bool((refs[0]|refs[1]) & ~i) for i in y)
            if a!="one_step":
                g = q["goal"]
                standalone, joint = [p["moves"] for p in proposal["programs"]]
                assert standalone[0]["tick"] == joint[1]["tick"] and standalone[0]["after"] == joint[1]["after"]
                assert joint[0] == h["head"] and g==proposal["reason"]["target"]["goal"]
                b0, yp, bh = refs
                s, j = y
                got = bool(j & g)
                combined = dominates(j, b0,yp,bh,s) and got
                assert q["source_support"]==combined
                extra = {str(g):sum(bool(p & g)*m for p,m in ((j,1),(bh,-1),(s,-1),(b0,1)))
                         for g in (1,2)}
                assert q["interaction"]==extra
                only_pair = got and not ((b0|bh|s)&g)
                out["target_recovered_by_full"] += got
                out["target_recovered_by_later_alone"] += bool(s & g)
                out["target_only_both"] += only_pair
                out["both_only_deadline"] += only_pair and g==1
                out["both_only_integrity"] += only_pair and g==2
                out["positive_diff_in_diff"] += extra[str(g)]>0
                out["source_support"] += combined
                if combined:
                    examples.append(dict(case=root, arm=a, plan=proposal, known=refs, tested=y,
                                         only_both=only_pair, contrast=extra))
            replies[root][a] = q
        elif k=="whole_candidates":
            assert 1 <= len(q["programs"]) <= 3 and q["programs"]["current"] == z["anchor"]
            for r, program in q["programs"].items():
                if r!="current":
                    totals[a]["full_candidates_"+str(len(program["moves"]))] += 1
                    assert any(row[-1] for row in q["sources"][r])
        elif k in ("whole_choice", "recheck_choice"):
            phase = k.removesuffix("_choice")
            check_choice(q, profiles[a,phase])
            role = q["choice"]["role"]
            if phase=="whole":
                w = next(e for e in events if e["kind"]=="whole_candidates" and e["arm"]==a)
                p = on_deck[a] = w["programs"][role]
                if role!="current":
                    moves = len(p["moves"])
                    totals[a]["kept_"+str(moves)] += 1
                    keeps.append(dict(arm=a, role=role, program=p, sources=w["sources"][role],
                                      proof=q["choice"], starts=[x["case"] for x in profiles[a,phase][role]]))
            else:
                p = on_deck[a]
                retained[a] = z["anchor"] if role=="anchor" else p
                totals[a]["returned_to_anchor"] += role=="anchor"
                if role=="current" and p!=z["anchor"]:
                    totals[a]["retained_"+str(len(p["moves"]))] += 1

    assert set(replies)==set(asked) and all(set(r)==set(arms) for r in replies.values())
    for root, pair in replies.items():
        fb, uni = pair["feedback_locus"], pair["uniform_locus"]
        assert fb["known"]==uni["known"]
        which = direction(fb["new"][1], uni["new"][1])
        matches["joint_final_"+which] += 1
        m = asked[root]["proposals"]
        s, t = (m[a]["programs"][1] for a in ("feedback_locus","uniform_locus"))
        if s == t:
            assert which=="same"
        else:
            matches["different_joint_"+which] += 1
    assert retained == z["final"]
    for a,t in totals.items():
        assert t["cases"] == z["totals"][a].get("test_0",0) == z["totals"][a].get("test_1",0)
        assert z["totals"][a]["ordinary_after"] == c["post_each"]*len(c["post_regions"])
    return dict(seed=seed, admitted=True, totals=totals, match=matches, sources=examples, keeps=keeps)


def main():
    out = HERE/"analysis1"
    out.mkdir()
    start = json.loads((HERE/"run1/start.json").read_bytes())
    end = json.loads((HERE/"run1/exit.json").read_bytes())
    assert end["code"] == end["parameter_updates"] == 0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    c = start["contract"]
    seeds = range(c["seed_start"],c["seed_start"]+c["candidates"])
    folder = HERE/"run1/data"
    assert {p.name for p in folder.iterdir()} == {f"{i}.json.gz" for i in seeds}
    results, counts = [], defaultdict(Counter)
    totals = {a:Counter() for a in c["arms"]}
    matches = Counter()
    for i in seeds:
        with gzip.open(folder/f"{i}.json.gz", "rt", encoding="utf8") as f:
            z = json.load(f)
        assert z["seed"] == i
        a = inspect(z,c)
        results.append(a)
        matches.update(a["match"])
        for key,h in z["totals"].items():
            counts[key].update(h)
        for key,h in a["totals"].items():
            totals[key].update(h)
    assert [a["seed"] for a in results if a["admitted"]] == end["enrolled"]
    assert counts == end["totals"]
    report = dict(cases=matches, totals=totals, runs=counts, seeds=results)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(dict(cases=matches, totals=totals, runs=counts), indent=2))


if __name__=="__main__":
    main()
