"""Predict the second actual outcome conditional on the known first, not a free delta."""
from functools import lru_cache
from math import exp, lgamma, log


def code(bits):
    x, y = bits
    return int(x) + 2 * int(y)


def relation(c, t):
    better = bool(t & ~c)
    worse = bool(c & ~t)
    return 3 if better and worse else 2 if better else 0 if worse else 1


def project(p, c):
    law = [0.] * 4
    for t, mass in enumerate(p):
        law[relation(c, t)] += mass
    return law


def entropy(p):
    return -sum(x * log(x) for x in p if x)


@lru_cache(maxsize=16384)
def marginals(n):
    return (tuple(sum(n[i:i+4]) for i in (0, 4, 8, 12)),
            tuple(sum(n[j::4]) for j in range(4)))


def integrated(n, a):
    return lgamma(a * len(n)) - lgamma(a * len(n) + sum(n)) + sum(lgamma(v + a) - lgamma(a) for v in n)


@lru_cache(maxsize=16384)
def log_evidence(n, joint):
    if joint:
        return integrated(n, .25)
    return sum(integrated(m, 1.) for m in marginals(n))


@lru_cache(maxsize=32768)
def predict(n, joint, reverse, current):
    """Known endpoint mass and a proper distribution of the other endpoint."""
    left, right = marginals(n)
    first, other = (right, left) if reverse else (left, right)
    pc = (first[current] + 1.) / (4 + sum(first))
    if joint:
        counts = n[current::4] if reverse else n[4*current:4*current+4]
        second = tuple((v + .25) / (sum(counts) + 1.) for v in counts)
    else:
        second = tuple((v + 1.) / (sum(other) + 4.) for v in other)
    return pc, second


def preference(p, c):
    result = project(p, c)
    return (1 + result[2] - result[0]) / 2


def inc(n, c, t, inverse):
    k = 4*t+c if inverse else 4*c+t
    return tuple(m + (i == k) for i, m in enumerate(n))


class OutcomeLaw:
    def __init__(self, pair, rows, offered, partitions):
        past = [tuple(r["x"]) for r in rows]
        states = list(dict.fromkeys(past + [tuple(x) for x in offered]))
        self.at = {x: i for i, x in enumerate(states)}
        self.notes = []
        for x, r in zip(past, rows, strict=True):
            u, v = r["req"] if r["programs"] == pair else r["req"][::-1]
            self.notes.append((self.at[x], code(u), code(v)))
        cuts = partitions(states) if any(relation(u, v) in (0, 2) for _, u, v in self.notes) else []
        weight = ([(0, .5)] + [(m, .5 / len(cuts)) for m in cuts]) if cuts else [(0, 1.)]
        self.hypotheses = []
        for mask, p in weight:
            n = [[0] * 16, [0] * 16]
            for j, c, t in self.notes:
                n[(mask >> j) & 1][4*c+t] += 1
            pools = tuple(tuple(t) for t in n)
            for joint in (False, True):
                logp = log(p) + sum(log_evidence(a, joint) for a in pools)
                self.hypotheses.append((mask, joint, logp, pools))
        self.partition_count = 1 + len(cuts)

    def read(self, x, reverse, current, condition, left):
        j = self.at[tuple(x)]
        anchors, matches = [], 0
        for index, a, b in self.notes:
            c, t = (b, a) if reverse else (a, b)
            if c == current:
                matches += 1
                if relation(c, t) in (0, 2):
                    anchors.append(index)
        refs = list(dict.fromkeys(anchors))
        models = []
        for mask, joint, logp, n in self.hypotheses:
            if joint and not condition:
                continue
            s = (mask >> j) & 1
            observed, p = predict(n[s], joint, reverse, current)
            models.append((mask, joint, s, p, logp + log(observed), n))
        high = max(t[4] for t in models)
        w = [exp(t[4] - high) for t in models]
        w = [v / sum(w) for v in w]
        mix = [sum(a * m[3][k] for a, m in zip(w, models, strict=True)) for k in range(4)]
        rel = project(mix, current)
        disagree = max(0., entropy(mix) - sum(a * entropy(m[3]) for a, m in zip(w, models, strict=True)))
        d = 0.
        active = any(any(((mask >> z) & 1) != s for z in refs) for mask, _, s, _, _, _ in models)
        if active:
            nref = len(refs)
            before, after = [0.] * nref, [[0.] * nref for _ in range(4)]
            for mass, (mask, joint, s, p, _, n) in zip(w, models, strict=True):
                applicable = [i for i, z in enumerate(refs) if ((mask >> z) & 1) != s]
                if not applicable:
                    continue
                p0 = preference(p, current)
                other = preference(predict(n[1-s], joint, reverse, current)[1], current)
                for r in applicable:
                    before[r] += mass * (p0 - other)
                for k in range(4):
                    n1 = inc(n[s], current, k, reverse)
                    p1 = preference(predict(n1, joint, reverse, current)[1], current)
                    for r in applicable:
                        after[k][r] += mass * p[k] * (p1 - other)
            d = sum(abs(after[k][r] - mix[k]*before[r]) for k in range(4) for r in range(nref)) / nref
        rank = (disagree + rel[2] / (1 + len(self.notes)) + d) / left
        return dict(known=current, absolute=mix, relative=rel, conditional_mass=sum(a for a, m in
                    zip(w, models, strict=True) if m[1]), disagreement=disagree, contrast=d,
                    matching_current=matches, anchors=len(refs), n=len(self.notes),
                    partitions=self.partition_count, ranking=rank)
