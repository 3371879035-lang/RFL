"""Preposterior value of a genuine comparison for the applicability of the same program pair."""
from functools import lru_cache
from math import comb, exp, lgamma, log


def signed(a, b):
    return tuple(int(y) - int(x) for x, y in zip(a, b, strict=True))


def outcome(d):
    if 1 in d:
        return 3 if -1 in d else 2
    return 0 if -1 in d else 1


def ordered(a, b):
    return ((b, a), True) if a > b else ((a, b), False)


def orient(answer, reverse):
    return (2 - answer) if reverse and answer in (0, 2) else answer


@lru_cache(maxsize=None)
def belief(pos, neg):
    n = pos + neg + 1
    return sum(comb(n, k) for k in range(pos + 1)) / (1 << n)


@lru_cache(maxsize=None)
def marginal(n):
    return lgamma(4) + sum(lgamma(x + 1) for x in n) - lgamma(4 + sum(n))


def partitions(x):
    """Masks on genuinely observed rows; complements and equivalent column cuts share one vote."""
    ans = set()
    full = (1 << len(x)) - 1
    for column in zip(*x, strict=True):
        keys = {}
        for i, v in enumerate(column):
            keys[v] = keys.get(v, 0) | (1 << i)
        low = 0
        for _, group in sorted(keys.items())[:-1]:
            low |= group
            ans.add(low ^ full if low & 1 else low)
    return sorted(ans)


class Boundary:
    def __init__(self, pair, previous, offered):
        self.pair = pair
        self.rows = [tuple(r["x"]) for r in previous]
        self.answers = []
        self.witnesses = {0: [], 1: [], 2: [], 3: []}
        for r in previous:
            p = r["programs"]
            d = signed(*r["req"]) if p == pair else signed(*r["req"][::-1])
            y = outcome(d)
            self.answers.append(y)
            self.witnesses[y].append(r["id"])
        self.states = list(dict.fromkeys(self.rows + [tuple(x) for x in offered]))
        self.index = {x: i for i, x in enumerate(self.states)}
        self.history = [self.index[x] for x in self.rows]
        self.anchors = tuple(dict.fromkeys(i for i, y in zip(self.history, self.answers, strict=True)
                                          if y in (0, 2)))
        self.pools = self.fit() if self.anchors else []

    def fit(self):
        cuts = partitions(self.states)
        masks = [0] + cuts
        prior = [0.] if not cuts else [log(.5)] + [log(.5 / len(cuts))] * len(cuts)
        pairs = []
        for h, p in zip(masks, prior, strict=True):
            n = [[0, 0, 0, 0], [0, 0, 0, 0]]
            for i, y in zip(self.history, self.answers, strict=True):
                n[(h >> i) & 1][y] += 1
            cells = tuple(tuple(a) for a in n)
            weight = p + sum(marginal(a) for a in cells)
            pairs.append((h, weight, cells))
        largest = max(t[1] for t in pairs)
        total = sum(exp(v - largest) for _, v, _ in pairs)
        return [(m, exp(v - largest) / total, n) for m, v, n in pairs]

    def value(self, x, reverse):
        positive = 0 if reverse else 2
        negative = 2 - positive
        witnesses = self.witnesses[positive]
        w = dict(previous=len(self.rows), supportive=witnesses, opposed=self.witnesses[negative],
                 mixed=self.witnesses[3], partitions=len(self.pools), bonus=0.,
                 anchor_contrasts=[], forecast=None)
        if not self.pools:
            return w
        test = self.index[tuple(x)]
        a = len(self.anchors)
        before = [0.] * a
        mass = [0.] * 4
        after = [[0.] * a for _ in range(4)]
        for mask, prior, n in self.pools:
            s = (mask >> test) & 1
            anchors = [(mask >> z) & 1 for z in self.anchors]
            r = [belief(nk[positive], nk[negative]) for nk in n]
            for j, z in enumerate(anchors):
                before[j] += prior * (r[s] - r[z])
            weight = prior / (4 + sum(n[s]))
            for y in range(4):
                p = weight * (1 + n[s][y])
                mass[y] += p
                post = belief(n[s][positive] + (y == positive), n[s][negative] + (y == negative))
                for j, z in enumerate(anchors):
                    if z != s:
                        after[y][j] += p * (post - r[z])
        # These are joint moments. Neither a hypothetical receipt nor a temporary gate enters memory.
        b = sum(abs(after[y][j] - mass[y] * before[j]) for y in range(4) for j in range(a)) / a
        return {**w, "bonus": b, "forecast": [mass[orient(y, reverse)] for y in range(4)],
                "anchor_contrasts": before}
