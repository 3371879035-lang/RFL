"""Hand-programmed evidence readout; all mutable data are actual practice memories."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import exp, lgamma, log

Programme = tuple[int, ...]
Visible = tuple[int, ...]


def outcome(bits):
    return sum(int(b) << i for i, b in enumerate(bits))


def relation(a, b):
    """+1 gain, -1 harm, 0 unchanged, 2 tradeoff; separate raw criteria."""
    if a == b:
        return 0
    if a & b == a:
        return 1
    if a & b == b:
        return -1
    return 2


def mass(counts):
    k = len(counts)
    denominator = sum(counts) + k / 2
    return tuple((x + .5) / denominator for x in counts)


@lru_cache(maxsize=32768)
def evidence(counts):
    k = len(counts)
    return lgamma(k / 2) - lgamma(sum(counts) + k / 2) + sum(
        lgamma(n + .5) - lgamma(.5) for n in counts
    )


def histogram(labels, k):
    counts = [0] * k
    for y in labels:
        counts[y] += 1
    return tuple(counts)


@lru_cache(maxsize=32768)
def response(matrix):
    k = len(matrix)
    all_counts = tuple(map(sum, zip(*matrix)))
    pooled = mass(all_counts)
    log_odds = sum(map(evidence, matrix)) - evidence(all_counts)
    row_weight = 1 / (1 + exp(-log_odds))
    return tuple(tuple(row_weight * x + (1 - row_weight) * y for x, y in zip(mass(row), pooled))
                 for row in matrix)


@lru_cache(maxsize=32768)
def value(natural, matrix):
    q = response(matrix)
    return sum(pc * sum(pt * sign for t, pt in enumerate(q[c])
                        if (sign := relation(c, t)) in (-1, 1))
               for c, pc in enumerate(mass(natural)))


def plus(counts, pos):
    return counts[:pos] + (counts[pos] + 1,) + counts[pos+1:]


def information(natural, matrix):
    """One possible real pair vs just its already budgeted ordinary side."""
    q = response(matrix)
    total = 0.
    for c, pc in enumerate(mass(natural)):
        one_more = plus(natural, c)
        base = value(one_more, matrix)
        for t, p in enumerate(q[c]):
            revised = matrix[:c] + (plus(matrix[c], t),) + matrix[c+1:]
            total += pc * p * abs(value(one_more, revised) - base)
    return total


@dataclass(frozen=True, order=True)
class Boundary:
    axis: int
    twice: int

    def branch(self, x: Visible):
        return int(2 * x[self.axis] > self.twice)


@dataclass(frozen=True)
class Rule:
    old: Programme
    new: Programme
    gate: Boundary | None
    fits: tuple
    support: tuple[bool, ...]

    def merit(self, x):
        j = self.gate.branch(x) if self.gate else 0
        return value(*self.fits[j]) if self.support[j] else 0


@dataclass(frozen=True)
class Policy:
    layers: tuple[tuple[Rule, ...], ...] = ()

    def choose(self, x: Visible, base: Programme) -> Programme:
        result = base
        for layer in self.layers:
            candidates = [(r.merit(x), r.new) for r in layer if r.old == result]
            if candidates:
                merit, new = max(candidates)
                if merit > 0:
                    result = new
        return result


def discover(rows):
    """Select no partition or an evidence-supported midpoint of actual conditions."""
    y = [(x, relation(a, b)) for x, a, b in rows]
    signs = {v for _, v in y}
    if not {-1, 1} <= signs:
        return None
    coordinates = [sorted(set(column)) for column in zip(*(x for x, _ in y))]
    choices = [Boundary(j, v + w) for j, z in enumerate(coordinates) for v, w in zip(z, z[1:])]
    if not choices:
        return None
    pooled = evidence(histogram((v + 1 for _, v in y), 4))
    best, boundary = pooled + log(len(choices)), None
    for gate in choices:
        left, right = [], []
        for x, mark in y:
            (right if gate.branch(x) else left).append(mark)
        if (left.count(1)-left.count(-1)) * (right.count(1)-right.count(-1)) >= 0:
            continue
        comparison = sum(evidence(histogram((v + 1 for v in z), 4)) for z in (left, right))
        if comparison > best:
            best, boundary = comparison, gate
    return boundary


class FeedbackHead:
    """One fixed output graph from ordinary memory and same-fork pair memory."""
    def __init__(self, criteria, split=True):
        self.k = 1 << criteria
        self.split = split
        self.ordinary = defaultdict(list)
        self.pairs = defaultdict(list)
        self.gates = {}
        self.fragments = set()

    def copy(self):
        reader = FeedbackHead(self.k.bit_length()-1, self.split)
        reader.ordinary.update((p, list(rows)) for p, rows in self.ordinary.items())
        reader.pairs.update((p, list(rows)) for p, rows in self.pairs.items())
        reader.gates.update(self.gates)
        reader.fragments.update(self.fragments)
        return reader

    def observed(self, x, programme, result, fragments):
        self.ordinary[programme].append((x, result))
        self.fragments.update(fragments)

    @staticmethod
    def key(a, b):
        return (a, b) if a < b else (b, a)

    def compared(self, x, a, b, c, t, fragments):
        key = self.key(a, b)
        self.fragments.update(fragments)
        rows = self.pairs[key]
        before = self.gates.get(key)
        rows.append((x, c, t) if a < b else (x, t, c))
        after = discover(rows) if self.split else None
        self.gates[key] = after
        return key, before, after

    def rows(self, a, b):
        data = self.pairs.get(self.key(a, b), ())
        return data if a < b else [(x, t, c) for x, c, t in data]

    def rule(self, a, b, split=None):
        gate = self.gates.get(self.key(a, b)) if split is not False else None
        ordered_pairs = self.rows(a, b)
        ordinary = self.ordinary.get(a, ())
        fits, support = [], []
        for j in range(2 if gate else 1):
            region = [(c, t) for x, c, t in ordered_pairs if gate is None or gate.branch(x) == j]
            natural = histogram((c for x, c in ordinary if gate is None or gate.branch(x) == j), self.k)
            joint = tuple(histogram((t for oc, t in region if oc == c), self.k) for c in range(self.k))
            fits.append((natural, joint))
            support.append(any(relation(c, t) == 1 for c, t in region))
        return Rule(a, b, gate, tuple(fits), tuple(support))

    def forecast(self, x, a, b):
        rule = self.rule(a, b)
        j = rule.gate.branch(x) if rule.gate else 0
        return rule.fits[j]

    def propose(self, current, touched, split=None):
        rules = []
        for a, b in sorted(touched):
            for old, new in ((a, b), (b, a)):
                rule = self.rule(old, new, split)
                merit = max((value(*stats) for flag, stats in zip(rule.support, rule.fits) if flag), default=0)
                if merit > 0:
                    rules.append(rule)
        # New practice can withdraw an earlier explanation, not just add exceptions.
        keep = [tuple(r for r in layer if self.key(r.old, r.new) not in touched)
                for layer in current.layers]
        if rules:
            keep.append(tuple(rules))
        return Policy(tuple(layer for layer in keep if layer))
