"""An ex-ante outcome law: routine feedback supplies the incumbent marginal, pairs supply responses."""
from math import exp, lgamma
from observed_law import code, relation


def side(gate, x):
    return int(gate is not None and 2*x[gate[0]] > gate[1])


def cat_evidence(n):
    return lgamma(4) + sum(lgamma(1+c) for c in n) - lgamma(4+sum(n))


def cat_predict(n):
    return tuple((1+c)/(4+sum(n)) for c in n)


def scopes(gate):
    return (None,) if gate is None else (None, tuple(gate))


def weights(logs):
    largest = max(logs)
    raw = [exp(x-largest) for x in logs]
    total = sum(raw)
    return [x/total for x in raw]


def fit_current(rows, gate):
    h, likelihood = [], []
    for g in scopes(gate):
        result = [[0]*4, [0]*4]
        for x, c in rows:
            result[side(g, x)][c] += 1
        counts = tuple(tuple(n) for n in result)
        h.append((g, tuple(map(cat_predict, counts))))
        likelihood.append(sum(map(cat_evidence, counts)))
    return tuple((g, w, d) for (g,d), w in zip(h, weights(likelihood), strict=True))


def fit_response(rows, gate):
    h, likelihood = [], []
    for g in scopes(gate):
        n = [[[0]*4 for _ in range(4)] for _ in range(2)]
        for x, c, t in rows:
            n[side(g, x)][c][t] += 1
        columns = [tuple(sum(row[k] for row in block) for k in range(4)) for block in n]
        h.append((g, tuple((cat_predict(col),)*4 for col in columns)))
        likelihood.append(sum(map(cat_evidence, columns)))
        h.append((g, tuple(tuple(map(cat_predict, block)) for block in n)))
        likelihood.append(sum(cat_evidence(slot) for block in n for slot in block))
    return tuple((g, w, d) for (g,d), w in zip(h, weights(likelihood), strict=True))


def current_probability(kernel, x):
    return [sum(w*d[side(g,x)][c] for g,w,d in kernel) for c in range(4)]


def forecast(rule, x):
    first = current_probability(rule["current"], x)
    jointly = [[0.]*4 for _ in range(4)]
    relative = [0.]*4
    for c, pc in enumerate(first):
        for t in range(4):
            pt = sum(w*d[side(g,x)][c][t] for g,w,d in rule["response"])
            probability = pc*pt
            jointly[c][t] = probability
            relative[relation(c,t)] += probability
    return dict(incumbent=first, joint=jointly, relative=relative, advantage=relative[2]-relative[0])


class Experience:
    def __init__(self):
        self.ordinary = {}

    def observe(self, point, run):
        if point is not None:
            u = tuple(run["chosen"][0]), bool(run["chosen"][1])
            self.ordinary.setdefault(u, []).append((point["atoms"], code(run["req"])))

    def samples(self, lab, u, ordinary, omit_success=False):
        if ordinary:
            return [r for r in self.ordinary.get(u, []) if not (omit_success and r[1] == 3)]
        return [(r["x"], code(r["req"][0])) for group in lab.index.values() for r in group
                if r["programs"][0] == u]


def prepare(clause, rows, paired):
    u, v, g = clause["a"], clause["b"], clause["gate"]
    responses = []
    for r in paired:
        a,b = r["req"] if r["programs"] == (u,v) else r["req"][::-1]
        responses.append((r["x"], code(a), code(b)))
    return dict(a=u, b=v, basis=clause["support"], ordinary_counts=tuple(sum(c==k for _,c in rows) for k in range(4)),
                pair_count=len(responses), current=fit_current(rows,g), response=fit_response(responses,g))
