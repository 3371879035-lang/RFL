"""A frozen interpreter for predicting and choosing questions from executed program evidence."""
from collections import Counter, defaultdict
from math import exp, lgamma, log


def prog(s):
    return tuple(s[0]), bool(s[1])


def delta(a, b):
    return [int(y) - int(x) for x, y in zip(a, b, strict=True)]


def category(d):
    return 2 if 1 in d and -1 not in d else 0 if -1 in d and 1 not in d else 1


def normalize(a, b):
    return ((b, a), True) if a > b else ((a, b), False)


def edit(a, b):
    """A directed syntactic difference, not yet an effect."""
    x, y = a[0], b[0]
    tags = tuple((i, x[i] if i < len(x) else -1, y[i] if i < len(y) else -1)
                 for i in range(max(len(x), len(y)))
                 if i >= min(len(x), len(y)) or x[i] != y[i])
    return tags + ((2, int(a[1]), int(b[1])),) if a[1] != b[1] else tags


def entropy(p):
    return -sum(x * log(x) for x in p)


def distribution(n, inverse=False):
    a, b, c = n
    z = a + b + c + 3
    p = [(a + 1) / z, (b + 1) / z, (c + 1) / z]
    return p[::-1] if inverse else p


def side(g, x):
    return int(g is not None and 2 * x[g[0]] > g[1])


def counts(rows, gate=None, branch=0):
    out = [0, 0, 0]
    for r in rows:
        if side(gate, r["x"]) == branch:
            out[r["canonical"]] += 1
    return out


def evidence(n):
    return sum(lgamma(x + 1) for x in n) + lgamma(3) - lgamma(sum(n) + 3)


def split(rows, latest, opposite):
    """Build a conditional competitor from two actually conflicting receipts."""
    best = None
    for i, (a, b) in enumerate(zip(latest["x"], opposite["x"], strict=True)):
        if a == b:
            continue
        gate = (i, a + b)
        na, nb = counts(rows, gate, 0), counts(rows, gate, 1)
        if (na[2] - na[0]) * (nb[2] - nb[0]) >= 0:
            continue
        score = round(evidence(na) + evidence(nb), 12)
        if best is None or score > best[0]:
            best = score, gate
    return None if best is None else best[1]


class Feedback:
    def __init__(self, fixed, borrowed):
        self.fixed = fixed
        self.fragments = dict(borrowed)
        self.completed = set()
        self.index = defaultdict(list)
        self.edit_counts = defaultdict(lambda: [0, 0, 0])
        self.gates = {}
        self.logs = [0., 0., 0.]

    def archive_ordinary(self, public, run, rid):
        if public is None:
            return
        word = prog(run["chosen"])[0]
        realized = [tok for tick, tok, page in run["slots"] if tick < len(word)]
        for tok in realized:
            self.fragments.setdefault(tok, rid)
        if not word and run["suffix"]:
            command = run["suffix"][0][0]
            kind = command // 8
            token = (command - public["go"][kind]) % 8 + 8 * kind
            self.fragments.setdefault(token, rid)
        if len(realized) == len(word):
            self.completed.add(tuple(word))

    def offers(self, before, rid, open_words):
        menu = {p: ("inherited", ()) for p in self.fixed if p != before}
        if open_words:
            for a, source in sorted(self.fragments.items()):
                menu.setdefault(((a,), before[1]), ("reuse", (source,)))
                for b, tail in sorted(self.fragments.items()):
                    if b < 8:
                        menu.setdefault(((a, b), before[1]), ("compose", (source, tail)))
            menu.setdefault(((), before[1]), ("omit", (rid,)))
        return [(p, why) for p, why in menu.items() if p != before]

    def forecast(self, x, a, b, left):
        q, inverse = normalize(a, b)
        rows = self.index.get(q, [])
        gate = self.gates.get(q)
        branch = side(gate, x)
        base = counts(rows)
        local = counts(rows, gate, branch)
        v = self.edit_counts.get(edit(a, b), [0, 0, 0])
        readings = [distribution(base, inverse), distribution(local, inverse), distribution(v)]
        high = max(self.logs)
        raw = [exp(z - high) for z in self.logs]
        w = [z / sum(raw) for z in raw]
        mix = [sum(f * p[y] for f, p in zip(w, readings, strict=True)) for y in range(3)]
        disagreement = max(0., entropy(mix) - sum(f * entropy(p) for f, p in zip(w, readings, strict=True)))
        return dict(experts=readings, mixture=mix, weights=w, gate=gate,
                    exact=len(rows), applicable=sum(local),
                    disagreement=disagreement, ranking=(disagreement + mix[2] / (1 + len(rows))) / left)

    def observe(self, identity, epoch, x, a, b, outs, forecast, kind):
        d = delta(*outs)
        y = category(d)
        q, inverse = normalize(a, b)
        old = self.index[q]
        rule = self.gates.get(q)
        s = side(rule, x)
        canonical = category(delta(outs[1], outs[0])) if inverse else y
        r = dict(id=identity, cycle=epoch, x=x, programs=(a, b), req=outs,
                 delta=d, y=y, canonical=canonical, kind=kind)
        opponent = next((p for p in reversed(old)
                         if {p["canonical"], r["canonical"]} == {0, 2} and side(rule, p["x"]) == s), None)
        old.append(r)
        fence = split(old, r, opponent) if opponent is not None else None
        if fence is not None and fence != rule:
            self.gates[q] = fence
            opened = dict(gate=fence, contrast=(opponent["id"], identity), pair=q)
        else:
            opened = None
        self.edit_counts[edit(a, b)][y] += 1
        self.edit_counts[edit(b, a)][category(delta(outs[1], outs[0]))] += 1
        for k, p in enumerate(forecast["experts"]):
            self.logs[k] += log(p[y])
        return r, opened

    def draft(self, epoch):
        clauses = []
        for q, history in self.index.items():
            gate = self.gates.get(q)
            for a, b in (q, q[::-1]):
                sources = tuple(r["id"] for r in history
                                if r["cycle"] == epoch and r["kind"] == "practice"
                                and r["programs"] == (a, b) and r["y"] == 2)
                if sources:
                    groups = tuple(tuple(counts(history, gate, z)) for z in range(2))
                    clauses.append(dict(a=a, b=b, inverse=a != q[0], gate=gate, groups=groups,
                                        support=sources))
        return clauses


def recommendation(rules, x, present):
    options = []
    for rule in rules:
        if rule["a"] != present:
            continue
        p = distribution(rule["groups"][side(rule["gate"], x)], rule["inverse"])
        value = round(p[2] - p[0], 12)
        if value > 0:
            options.append((value, rule["b"]))
    return max(options, key=lambda z: z[0])[1] if options else present
