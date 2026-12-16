"""Evaluator and real episode interaction; never imported by the factor learner."""
import numpy as np

FAMILIES = ("single","either","joint","null_noise","parity")
ALL = tuple(range(16))


def setup(family, seed):
    rw, ro, rn, rm, rb, rr, rt, rd = [np.random.default_rng(q)
        for q in np.random.SeedSequence(int(seed)).spawn(8)]
    i, j = rw.choice(4, 2, replace=False).tolist()
    v, z = rw.integers(0, 2, 2).tolist()
    good, bad = float(rw.uniform(.75,.90)), float(rw.uniform(.10,.35))
    probs = []
    for a in ALL:
        li, lj = ((a >> i) & 1) == v, ((a >> j) & 1) == z
        risk = {"single":li, "either":li or lj, "joint":li and lj, "parity":li != lj, "null_noise":False}[family]
        probs.append((good+bad)/2 if family == "null_noise" else bad if risk else good)
    incumbent = int(ro.integers(16))
    prefix = ro.permutation([incumbent, incumbent ^ 15] * 8).tolist()
    menus = [sorted(rm.choice(16, 2, replace=False).tolist()) for _ in range(32)]
    schedule = dict(prefix=prefix, menus=menus,
                    balanced=rb.permutation([a for a in ALL if (a^incumbent).bit_count()%2==1]).tolist(),
                    random=rr.integers(16,size=8).tolist(), tie=rt.random((56,5)).tolist(),
                    diagnostic=rd.permutation(10).tolist())
    hidden = dict(positions=[i,j], harmful_levels=[v,z], p_good=good, p_bad=bad,
                  probabilities=probs, uniforms=rn.random(56).tolist())
    return schedule, hidden


class Episode:
    def __init__(self, probabilities, u):
        self._p, self._u = probabilities, u
        self.actions = []

    def obs(self):
        t = len(self.actions)
        return [0., t/4, *[2.*self.actions[j]-1. if j<t else 0. for j in range(3)]]

    def step(self, action):
        self.actions.append(int(action))
        terminal = len(self.actions) == 4
        feedback = [0.,0.]
        if terminal:
            plan = sum(a << j for j, a in enumerate(self.actions))
            success = int(self._u < self._p[plan])
            feedback = [float(success), float(1-success)]
        return self.obs(), feedback, terminal


def focal_fail(prefix_records):
    counts = {}
    for p, y in prefix_records:
        if not y:
            counts[p] = 1+counts.get(p,0)
    return max(counts, key=counts.get) if counts else None
