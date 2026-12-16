"""Plan a real question by the action differences its possible answers would cause."""
from collections import defaultdict
from itertools import product
from math import log,prod
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V268 = HERE.parent / "active_memory_test_v268"
sys.path.insert(0, str(V268))

from applicability import Memory, infer_weighted, kernel, packet, sigmoid, suggest
from revision import allowed, category, dlt, learn_receipts, plan
from effect_memory import compare


def key(row):
    return plan(row["from"]), plan(row["to"])


def code(p):
    if p is None:
        return None
    return (*key(p), tuple(p["test"]) if p["test"] is not None else None)


def legal_labels(req):
    return sorted({category(dlt(req, r)) for r in product((False, True), repeat=2)})


def answers(spec, req):
    labels = legal_labels(req)
    probs = [{i: f["mixture"][i] / sum(f["mixture"][j] for j in labels) for i in labels}
             for f in spec["expect"]]
    for ys in product(labels, repeat=len(probs)):
        yield ys, prod(p[y] for p, y in zip(probs, ys, strict=True))


class Weights:
    """A pure hypothetical increment to exactly one ordered pair's weight."""
    def __init__(self, model, x, likelihood_ratio):
        self.model, self.x, self.lr = model, x, likelihood_ratio

    def weight(self, q, x):
        total = sum((1 + kernel(x, a)) / 2 * b for a, b in self.model.examined.get(q, ()))
        if self.lr:
            total += (1 + kernel(x, self.x)) / 2 * self.lr
        return sigmoid(total)


class View:
    def __init__(self, model, history, cycle):
        self.model, self.cycle = model, cycle
        self.by = defaultdict(list)
        for r in history:
            self.by[key(r)].append(r)
        self.extras = {}
        self.base = {k: self.fit(k) for k in self.by}

    def older(self, q):
        if q not in self.extras:
            source, target = q
            self.extras[q] = [v for e in self.model.events.values()
                              if e["cycle"] < self.cycle and plan(e["current"]) != source
                              if (v := compare(e, source, target)) is not None]
        return self.extras[q]

    def fit(self, q, atoms=None, y=None, forecast=None):
        rows = self.by.get(q, [])
        lr = 0.
        if y is not None:
            # This is just a labeled point passed to the pure scorer, NOT a receipt or a task.
            rows = rows + [dict(id="@branch", atoms=atoms, cycle=self.cycle, y=y,
                                **{"from": q[0], "to": q[1]})]
            lr = log(forecast["relations"][y]) - log(forecast["direct"][y])
        if not any(r["cycle"] == self.cycle and r["y"] == 2 for r in rows):
            return None
        rows = rows + self.older(q)
        wt = Weights(self.model, atoms, lr)
        proposal = infer_weighted(rows, self.cycle, wt)
        if proposal is None:
            return None
        take = [(r["y"], wt.weight(q, r["atoms"]) if "recorded_cells" in r else 1.)
                for r in rows if allowed(proposal["test"], r["atoms"])]
        yes = sum(w for a, w in take if a == 2)
        no = sum(w for a, w in take if a == 0)
        rank = ((yes - no) / (3 + sum(w for _, w in take)), yes,
                -int(proposal["test"] is not None), -len(q[1][0]))
        return rank, code(proposal)

    def project(self, spec, record, reply):
        x = record["point"]["atoms"]
        pairs = [key(p) for p in spec["expect"]]
        probs = list(answers(spec, reply))
        ys = sorted({a for labels, _ in probs for a in labels})
        group_order = {k: i for i, k in enumerate(dict.fromkeys([*self.by, *pairs]))}
        unasked = [v for q, f in self.base.items() if q not in pairs and f is not None
                   for v in ((f[0], -group_order[q], f[1]),)]
        best_base = max(unasked, default=None, key=lambda a: a[:2])
        fits = [{y: (f[0], -group_order[q], f[1]) if (f := self.fit(q, x, y, pred)) else None
                 for y in ys} for q, pred in zip(pairs, spec["expect"], strict=True)]
        result = []
        for labels, mass in probs:
            items = [best_base] + [f[y] for f, y in zip(fits, labels, strict=True)]
            v = max((a for a in items if a is not None), default=None, key=lambda a: a[:2])
            result.append((labels, mass, v[-1] if v else None))
        return result


def reaction(recipe, atoms, current):
    if recipe is None:
        return current
    a, b, test = recipe
    return b if current == a and allowed(test, atoms) else current


def disagreement(branches, contexts):
    if not contexts:
        return 0.
    total = 0.
    for x, current in contexts:
        p = defaultdict(float)
        for _, mass, recipe in branches:
            p[reaction(recipe, x, current)] += mass
        total += max(0., 1. - sum(n*n for n in p.values()))
    return total / len(contexts)


def choose(ready, policy, origin, history, mem, cycle, public, role):
    available = [packet(r, o, origin, history, mem) for r, o in ready]
    reader = max(range(len(available)), key=lambda j: round(available[j]["information"], 12))
    view = View(mem, history, cycle)
    ctx = [(k, x, policy.at(x)) for k, x in public]
    if role == "decision":
        idxs = range(len(available))
    else:
        idxs = (reader if role == "reader" else 0,)
    branch, scores = {}, {}
    for j in idxs:
        r, o = ready[j]
        branch[j] = view.project(available[j], r, o["req"])
        scores[j] = disagreement(branch[j], [(x, a) for i, x, a in ctx if i != r["id"]])
    i = max(idxs, key=lambda j: (round(scores[j], 12), round(available[j]["information"], 12)))
    a = available[i]
    return dict(chosen=a, available=[q["id"] for q in available], reader=available[reader]["id"],
                indices=list(scores), scores=list(scores.values()),
                preanswer=branch[i], other_views=len(public)-1)


def clone(mem):
    other = Memory()
    other.events.update(mem.events)
    other.examined.update({k: v[:] for k, v in mem.examined.items()})
    return other


def without_answer(start, past, answered, omit, origin, cycle):
    """Counterfactual exposure to a subset of the same *real* packet sequence."""
    mem = clone(start)
    obs = []
    for j, event in enumerate(answered):
        if j == omit:
            continue
        q = plan(event["current"])
        p = [mem.forecast(q, plan(o["strategy"]), event["atoms"]) for o in event["grid"][1:]]
        mem.receive(event, p)
        obs.extend(learn_receipts(event, "current", origin, cycle))
    proposal, _ = suggest(mem, past + obs, obs, cycle, "calibrated")
    return proposal
