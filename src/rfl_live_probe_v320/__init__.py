"""Design an intervention to get a live answer, using only full, matched past attempts."""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from math import exp, lgamma

from rfl_recurrence import subset_value as merit

ACTIONS = (0, 1, 2, 3)
PRIOR = (.5, .5, 2., .5, .5)
MASS = sum(PRIOR)
NORM = lgamma(MASS) - sum(map(lgamma, PRIOR))


def evidence(y):
    counts = Counter(y)
    return NORM + sum(lgamma(a + counts[i-2]) for i, a in enumerate(PRIOR)) - lgamma(MASS+len(y))


def response(step):
    if isinstance(step, dict):
        return (step["made"], step["heat"]-step["at"]["x"][1],
                int(step["damaged"]), int(step["missed"]))
    return (step.made, step.heat-step.at.x[1], int(step.damaged), int(step.missed))


@dataclass(frozen=True)
class Direct:
    root: int
    frame: tuple
    action: int
    reference: int
    result: int

    @property
    def value(self):
        return merit(self.reference, self.result)


@dataclass(frozen=True)
class Answer:
    root: int
    frame: tuple
    probe: int
    reply: tuple | None
    reference: int
    alone: int
    after: tuple | None

    def extra(self, b):
        return merit(self.reference, self.after[b])-merit(self.reference, self.alone)


def value(values, indices, weights):
    mass = used = 0.
    for i in indices:
        w = weights[i]
        mass += w
        used += w*values[i]
    return used/(MASS+mass)


class ResponseHead:
    """The alternative to ignoring the reply is learned from incompatible real effects."""
    def __init__(self, replies, y):
        self.y = tuple(y)
        indices = tuple(i for i, o in enumerate(replies) if o is not None)
        v = [y[i] for i in indices]
        self.indices = indices
        self.scopes = ()
        self.weight_base = 1.
        if not any(i > 0 for i in v) or not any(i < 0 for i in v):
            return
        scopes = {}
        for j in range(len(replies[indices[0]])):
            ordered = sorted(indices, key=lambda i: replies[i][j])
            for k, (a, b) in enumerate(zip(ordered, ordered[1:]), 1):
                lo, hi = replies[a][j], replies[b][j]
                if lo == hi:
                    continue
                left, right = tuple(ordered[:k]), tuple(ordered[k:])
                l, r = [y[i] for i in left], [y[i] for i in right]
                if (sum(l) > 0) == (sum(r) > 0):
                    continue
                s, t = tuple(sorted(left)), tuple(sorted(right))
                scopes.setdefault(min(s, t), (j, lo+hi, s, t, evidence(l)+evidence(r)))
        if not scopes:
            return
        h = evidence(v)
        odds = [exp(z-h)/len(scopes) for *_, z in scopes.values()]
        self.weight_base = 1/(1+sum(odds))
        self.scopes = tuple((*s[:4], p*self.weight_base) for s, p in zip(scopes.values(), odds, strict=True))

    def read(self, reply, w):
        if reply is None:
            return 0.
        z = value(self.y, self.indices, w)*self.weight_base
        for j, midpoint, l, r, p in self.scopes:
            z += p*value(self.y, l if 2*reply[j] <= midpoint else r, w)
        return z


def choose(scores):
    v, _, b = max((v, -b, b) for b, v in enumerate(scores))
    return (v, b) if v > 0 else (0., None)


@dataclass(frozen=True)
class Offer:
    mode: str = "keep"
    action: int | None = None
    commit: int | None = None
    pre: float = 0.
    informed: float = 0.
    blind: float = 0.
    info: float = 0.
    samples: int = 0
    alternatives: int = 0


class Probe:
    def __init__(self, q, rows, scale):
        self.q, self.rows, self.scale = q, rows, scale
        self.replies = tuple(r.reply for r in rows)
        self.heads = tuple(ResponseHead(self.replies, [r.extra(b) if r.reply is not None else None for r in rows]) for b in ACTIONS)

    def weights(self, x):
        return tuple(weight(x, r.frame, self.scale) for r in self.rows)

    def tail(self, reply, w):
        return tuple(h.read(reply, w) for h in self.heads)

    def offer(self, x, pre):
        if not self.rows:
            return Offer("ask", self.q, pre=pre, informed=pre, blind=pre)
        w = self.weights(x)
        dist = Counter()
        for o, v in zip(self.replies, w, strict=True):
            dist[o] += v
        mass = sum(dist.values())
        totals = [0.]*len(ACTIONS)
        live = 0.
        actions = set()
        for o, n in dist.items():
            scores = self.tail(o, w)
            m, b = choose(scores)
            live += n*m/mass
            if o is not None:
                actions.add(b)
            for i, s in enumerate(scores):
                totals[i] += n*s/mass
        fixed, b = choose(totals)
        return Offer("ask", self.q, b, pre, pre+live, pre+fixed, max(0., live-fixed),
                     len(w), len(actions))


def weight(a, b, scale):
    return (1+sum(abs(x-y)/s for x, y, s in zip(a,b,scale,strict=True))/len(a))**-2


class Memory:
    def __init__(self, direct=(), replies=()):
        self.direct = {(r.root, r.action):r for r in direct}
        self.replies = {(r.root, r.probe):r for r in replies}

    def add_direct(self, d):
        if (p := self.direct.setdefault((d.root,d.action),d)) != d:
            raise ValueError((p,d))
        self.__dict__.pop("view",None)

    def hear(self, r):
        self.add_direct(Direct(r.root,r.frame,r.probe,r.reference,r.alone))
        self.replies[r.root,r.probe] = r

    @cached_property
    def view(self):
        return Inquiry(tuple(self.direct.values()),tuple(self.replies.values()))


class Inquiry:
    def __init__(self, direct, replies):
        self.direct, self.replies = direct, replies
        scale = tuple(max(1, max(v)-min(v)) for v in zip(*(r.frame for r in direct))) if direct else ()
        self.probes = tuple(Probe(q,tuple(r for r in replies if r.probe==q),scale) for q in ACTIONS)
        self.before = tuple(tuple(r for r in direct if r.action==q) for q in ACTIONS)
        self.scale = scale
        self.cache = {}

    def forecast(self, x):
        if x not in self.cache:
            a, old = x[-2:]
            tests = []
            for q, rs, p in zip(ACTIONS,self.before,self.probes,strict=True):
                if q == a:
                    continue
                w = tuple(weight(x,r.frame,self.scale) for r in rs)
                z = value(tuple(r.value for r in rs),range(len(rs)),w)
                tests.append(p.offer(x,z))
            self.cache[x] = tuple(tests)
        return self.cache[x]

    def question(self, frame, order, active):
        p = {o.action:o for o in self.forecast(frame)}
        return max((p[b] for b in order if b in p),
                   key=lambda v:(v.info if active else 0.,-v.samples))

    def decide(self, x, mode):
        offers = self.forecast(x)
        direct = max(offers,key=lambda o:(o.pre,o.action==x[-1],-o.action))
        fallback = (Offer("act",direct.action,pre=direct.pre,informed=direct.pre,blind=direct.pre)
                    if direct.pre > 0 else Offer())
        if mode == "direct":
            return fallback
        if mode == "commit":
            other = max(offers,key=lambda o:(o.blind,-o.action))
            return other if other.commit is not None and other.blind > fallback.pre+1e-12 else fallback
        other = max(offers,key=lambda o:(o.informed if o.info>1e-12 else -2.,o.info,-o.action))
        return other if other.info>1e-12 and other.informed > fallback.pre+1e-12 else fallback

    def read(self, x, offer, reply):
        p = self.probes[offer.action]
        scores = p.tail(reply,p.weights(x))
        return choose(scores)[1],scores

