
"""Matched follow-up experiments for a frozen, feedback-conditioned controller."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from rfl_response_crossover_v325 import ACTIONS, Follow, Local, before


def dominance(a, b):
    """Pairwise order only: a trade is observed, but neither side wins it."""
    return int(a != b and a & b == b) - int(a != b and a & b == a)


@dataclass(frozen=True)
class Trio:
    next: object
    pair: tuple
    outcomes: tuple
    steps: tuple

    def follows(self):
        return tuple(Follow(self.next, b, self.outcomes[0], y, (self.steps[0], cost))
                     for b, y, cost in zip(self.pair, self.outcomes[1:], self.steps[1:], strict=True))

    @property
    def margin(self):
        return dominance(*self.outcomes[1:])


def scope(n):
    return n.first, n.site.current[-1]


def seen(n, mode):
    # The masked controller gets the same reachable decision and incumbent
    # recommendation, not the new physical response or resulting state values.
    return n.context("live") if mode == "live" else (*before(n.site), n.normal)


class Book:
    def __init__(self, prior=(), trials=()):
        self.trials = tuple(trials)
        self.rows = (*prior, *(f for tr in self.trials for f in tr.follows()))
        direct, matched = defaultdict(list), defaultdict(list)
        for r in self.rows:
            direct[scope(r.next), r.second].append(r)
        for tr in self.trials:
            matched[scope(tr.next), tr.pair].append(tr)
        self.coverage = Counter({k: len(rows) for k, rows in matched.items()})
        self.natural = {}
        self.duels = {}
        for mode in ("live", "masked"):
            enc = lambda r, mode=mode: seen(r.next, mode)
            self.natural[mode] = {k: Local(rows, enc, lambda x: x.value) for k, rows in direct.items()}
            self.duels[mode] = {k: Local(rows, enc, lambda x: x.margin) for k, rows in matched.items()}

    def estimates(self, n, mode):
        items = self.natural[mode]
        x = seen(n, mode)
        return {b: items[scope(n), b].ask(x)[0] if (scope(n), b) in items else 0.
                for b in ACTIONS if b != n.normal}

    def margins(self, n, mode):
        items = self.duels[mode]
        x = seen(n, mode)
        return {(a,b): items[scope(n), (a,b)].ask(x)[0]
                for a,b in combinations((b for b in ACTIONS if b != n.normal), 2)
                if (scope(n), (a,b)) in items}

    def read(self, n, mode):
        separate = self.estimates(n, "masked" if mode=="masked" else "live")
        pool = [b for b,v in separate.items() if v>1e-12]
        margins = {} if mode=="marginal" else self.margins(n, mode)
        # A replacement must have positive evidence versus the original.
        # Among replacements compare actually tried pairs. A missing pairing
        # can use separate estimates as a prediction, never as an observation.
        votes = dict.fromkeys(pool, 0.)
        for a,b in combinations(pool, 2):
            d = margins.get((a,b), separate[a]-separate[b])
            votes[a] += d
            votes[b] -= d
        a = max(pool, key=lambda b:(round(votes[b],12),round(separate[b],12),-b), default=None)
        return a, dict(natural=tuple(separate.items()), matched=tuple((*pair,v) for pair,v in margins.items()),
                       votes=tuple(votes.items()))

    def question(self, n, mode, order):
        pairs = tuple(tuple(sorted(p)) for p in combinations((b for b in order if b != n.normal), 2))
        if mode == "coverage":
            p = min(pairs, key=lambda k:self.coverage[scope(n),k])
            return p, dict(count=self.coverage[scope(n),p])
        natural = self.estimates(n, "live")
        live, masked = (self.margins(n, v) for v in ("live", "masked"))
        plain = self.estimates(n, "masked")
        possibilities = {}
        for a,b in pairs:
            pair = a,b
            d = natural[a]-natural[b]
            d0 = plain[a]-plain[b]
            dl, dm = live.get(pair,d), masked.get(pair,d0)
            possibilities[pair] = dict(separate=d, paired=dl, masked=dm,
                                       count=self.coverage[scope(n),pair],
                                       plausible=int(natural[a]>0)+int(natural[b]>0),
                                       reverses=dl*d<0 or dl*dm<0)
        def rank(p):
            q = possibilities[p]
            gap=max(abs(q["paired"]-q["masked"]),abs(q["paired"]-q["separate"]))
            return q["reverses"], round(gap,12), -q["count"], q["plausible"]
        p=max(pairs,key=rank)
        return p,possibilities[p]
