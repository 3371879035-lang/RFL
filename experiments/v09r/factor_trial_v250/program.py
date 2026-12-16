"""A frozen factor encoder and outcome memory. No world labels, simulator or oracle imports."""
from itertools import combinations, product
import numpy as np
import torch
from torch import nn

D = 4
BITS = np.array([[(a >> j) & 1 for j in range(D)] for a in range(1 << D)], dtype=np.int64)
SUBSETS = [(j,) for j in range(D)] + list(combinations(range(D), 2))
MASKS = [sum(1 << j for j in s) for s in SUBSETS]


def contrasts(prob, focal):
    return np.array([prob[focal ^ m] - max(prob[focal ^ t] for t in range(m) if (t & m) == t)
                     for m in MASKS], dtype=float)


def top_guesses(ds, tie):
    scores = np.round(ds, 12)
    return [int(i) for i in np.lexsort((tie, -scores)) if scores[i] > 0][:2]


def choose_max(scores, options, u):
    opt = np.asarray(options)
    v = np.round(np.asarray(scores)[opt], 12)
    best = opt[v == v.max()]
    return int(best[int(u * len(best))])


class FactorNet(nn.Module):
    def __init__(self):
        super().__init__()
        shapes = [()] + [((j, 1),) for j in range(D)] + [
            ((i, z), (j, t)) for i, j in combinations(range(D), 2) for z, t in product((0,1), repeat=2)]
        self.pattern = nn.Linear(D, len(shapes), dtype=torch.float64)
        with torch.no_grad():
            self.pattern.weight.zero_()
            self.pattern.bias.zero_()
            for h, shape in enumerate(shapes[1:], 1):
                self.pattern.bias[h] = sum(z == 0 for _, z in shape) - len(shape) + 1
                for j, z in shape:
                    self.pattern.weight[h, j] = 2*z-1
        self.register_buffer("prior", torch.tensor([1/3]+[1/(3*D)]*D+
                             [1/(3*(len(shapes)-D-1))]*(len(shapes)-D-1), dtype=torch.float64))
        self.requires_grad_(False)
        self.eval()

    def forward(self, choices):
        return self.pattern(choices).relu()


class FactorMemory:
    """Count terminal facts once. Array columns index hypotheses, not independent episodes."""
    def __init__(self, net):
        self.b = net(torch.from_numpy(BITS).double()).detach().numpy().astype(np.int64)
        self.h = np.arange(self.b.shape[1])
        self.n = np.zeros((len(self.h), 2), dtype=np.int64)
        self.s = self.n.copy()
        self.logw = np.log(net.prior.numpy())
        self.num_real = 0

    def prediction(self):
        w = np.exp(self.logw - self.logw.max())
        w /= w.sum()
        p = (1. + self.s[self.h, self.b])/(2. + self.n[self.h, self.b])
        return w, p, p @ w

    def observe(self, action_plan, real_success):
        g = self.b[action_plan]
        n, s = self.n[self.h, g], self.s[self.h, g]
        p = (1.+s)/(2.+n)
        self.logw += np.log(p) if real_success else np.log1p(-p)
        self.n[self.h, g] += 1
        self.s[self.h, g] += int(real_success)
        self.num_real += 1

    def trial_scores(self, mode):
        w, p, m = self.prediction()
        if mode == "ordinary":
            return m
        if mode == "info":
            def entropy(x): return -x*np.log(x) - (1-x)*np.log1p(-x)
            return entropy(m) - entropy(p) @ w
        if mode != "value":
            raise ValueError(mode)
        # a = hypothetical test; b = next potential plan; h = structure.
        same = self.b[:, None, :] == self.b[None, :, :]
        den = 3. + self.n[self.h, self.b]
        ranks = np.arange(len(m)) / (len(m)*(len(m)-1)/2)
        base = np.sort(m) @ ranks
        expect = np.zeros_like(m)
        for y in (0, 1):
            outcome = p if y else 1.-p
            marg = m if y else 1.-m
            wn = outcome * w / marg[:, None]
            means = p[None, :, :] + same * ((y-p)/den)[:, None, :]
            new_m = np.einsum("abh,ah->ab", means, wn)
            expect += marg * (np.sort(new_m, axis=1) @ ranks)
        return m + 32. * (expect - base)

    def snapshot(self, focal, tie):
        w, _, m = self.prediction()
        ds = None if focal is None else contrasts(m, focal)
        return dict(real=self.num_real, means=m.tolist(), weight=w.tolist(),
                    delta=None if ds is None else ds.tolist(),
                    top=[] if ds is None else top_guesses(ds, tie))
