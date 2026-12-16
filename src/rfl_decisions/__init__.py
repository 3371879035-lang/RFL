"""Frozen feedback arithmetic over actual decision sites, not a world model."""
from collections import defaultdict
from dataclasses import dataclass
from math import sqrt

from rfl_practice import Boundary, discover, relation


@dataclass(frozen=True)
class Visit:
    t: int
    x: tuple[int, ...]
    base: int
    action: int


@dataclass(frozen=True)
class Contrast:
    case: int
    visit: Visit
    other: int
    ordinary: int
    alternative: int


def signed(c, t):
    r = relation(c, t)
    return 0 if r == 2 else r


def estimate(rows):
    ds = [signed(f.ordinary, f.alternative) for f in rows]
    n = len(ds)
    s = sum(ds)
    mean = s / (n + 2)
    changes = (ds.count(-1)+.5, ds.count(0)+1, ds.count(1)+.5)
    info = sum(p * abs(d - mean) for p, d in zip(changes, (-1, 0, 1))) / ((n+2)*(n+3))
    return mean, info


@dataclass(frozen=True)
class Edit:
    at: int
    prior: int
    replacement: int
    cut: Boundary | None
    side: int
    merit: float

    def fits(self, t, x, action):
        return (t == self.at and action == self.prior
                and (self.cut is None or self.cut.branch(x) == self.side))


@dataclass(frozen=True)
class Policy:
    layers: tuple[tuple[Edit, ...], ...] = ()

    def action(self, t, x, base):
        a = base
        for level in self.layers:
            proposals = [(e.merit, e.replacement) for e in level if e.fits(t, x, a)]
            if proposals:
                _, a = max(proposals)
        return a


class Book:
    def __init__(self, split=True):
        self.split = split
        self.facts = defaultdict(list)
        self.gates = {}

    def copy(self):
        mem = Book(self.split)
        mem.facts.update((k, list(v)) for k, v in self.facts.items())
        mem.gates.update(self.gates)
        return mem

    def admit(self, fact):
        key = (fact.visit.action, fact.other)
        before = self.gates.get(key)
        rows = self.facts[key]
        rows.append(fact)
        after = discover([(r.visit.x, r.ordinary, r.alternative) for r in rows]) if self.split else None
        self.gates[key] = after
        return key, before, after

    def assess(self, site, other, observed=None):
        key = (site.action, other)
        all_rows = self.facts.get(key, ())
        gate = self.gates.get(key)
        domain = [f for f in all_rows if gate is None or gate.branch(f.visit.x) == gate.branch(site.x)]
        # Apply the same observed-outcome read to both models when it has data.
        if observed is not None:
            same = [f for f in domain if f.ordinary == observed]
            if same:
                domain = same
                base = [f for f in all_rows if f.ordinary == observed]
            else:
                base = all_rows
        else:
            base = all_rows
        score, info = estimate(domain)
        pooled, _ = estimate(base)
        asked_here = sum(f.visit.t == site.t for f in all_rows)
        rank = (max(0., score)+info)/sqrt(1+asked_here) + abs(score-pooled)
        return rank, score, info, asked_here, len(domain)

    def propose(self, current, touched, no_new_partition=False):
        new = []
        for a, b in sorted(touched):
            gate = None if no_new_partition else self.gates.get((a,b))
            for side in range(2 if gate else 1):
                region = [f for f in self.facts[(a,b)]
                          if gate is None or gate.branch(f.visit.x) == side]
                proven = sorted({f.visit.t for f in region if signed(f.ordinary, f.alternative) == 1})
                proposals = []
                for at in proven:
                    here = [f for f in region if f.visit.t == at]
                    background, _ = estimate([f for f in region if f.visit.t != at])
                    total = sum(signed(f.ordinary, f.alternative) for f in here)
                    weight = (total+background)/(len(here)+3)
                    if weight > 0:
                        proposals.append((weight, len(here), -at))
                if proposals:
                    weight, _, t = max(proposals)
                    new.append(Edit(-t, a, b, gate, side, weight))
        prior = tuple(tuple(e for e in level if (e.prior,e.replacement) not in touched) for level in current.layers)
        return Policy(tuple(level for level in (*prior, tuple(new)) if level))
