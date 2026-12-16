"""A learned comparison of a current policy and one verified challenger."""
import numpy as np
import torch
from torch import nn

METHODS = ('D', 'M', 'J')
DIFF = (np.arange(3)[None, :] - np.arange(3)[:, None]).reshape(9)
DELTA = np.eye(5, dtype=np.float32)[DIFF + 2]
ROW = np.repeat(np.eye(3, dtype=np.float32), 3, axis=0)
COL = np.tile(np.eye(3, dtype=np.float32), (3, 1))

def joint_prior(anchor, response, candidate, incumbent):
    # Anchor states are signed primary effect × route relation, in that order.
    q = (anchor[..., None] * response[np.arange(len(candidate)), candidate])
    q = q.reshape(-1, 3, 3, 3).sum(axis=2)
    q[~incumbent, 1] = q[~incumbent].sum(axis=1)
    q[~incumbent, ::2] = 0.
    legal = np.ones_like(q, dtype=bool)
    legal[~incumbent, ::2] = False
    q = np.where(legal, np.maximum(q, 1e-9), 0.).reshape(-1, 9)
    return (q / q.sum(1, keepdims=True)).astype('f')

def pair_input(x, candidate, incumbent, prior):
    return np.column_stack((x, np.eye(4)[candidate], incumbent, prior)).astype('f')

def distribution(resid, prior):
    fixed = prior.clamp_min(torch.finfo(prior.dtype).tiny).log().masked_fill(prior == 0., -torch.inf)
    return (resid + fixed).softmax(dim=-1)

def likelihood(method, probs, yi, yc, has_incumbent):
    left, right = yi + 1, yc + 1
    ix = torch.arange(len(yi))
    def lp(p):
        return p.clamp_min(torch.finfo(p.dtype).tiny).log()
    if method == 'D':
        return -lp((probs @ torch.from_numpy(DELTA))[ix, yc - yi + 2]).mean()
    if method == 'J':
        return -lp(probs[ix, 3 * left + right]).mean()
    a = lp((probs @ torch.from_numpy(ROW))[ix, left])
    b = lp((probs @ torch.from_numpy(COL))[ix, right])
    return -torch.where(has_incumbent, (a + b) / 2, b).mean()

def delta_prob(probs):
    return probs @ DELTA

def value(probs):
    return probs @ DIFF

class Learner:
    def __init__(self, method, seed, lr):
        self.method = method
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(114, 64), nn.Tanh(), nn.Linear(64, 64),
                                 nn.Tanh(), nn.Linear(64, 9))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=.0001)
        self.rng = np.random.default_rng(seed + 131)
        self.memory = []

    def learn(self, x, prior, yi, yc, active, steps, batch):
        self.memory.append((x, prior, yi, yc, active))
        z, q, iy, cy, a = [torch.from_numpy(np.concatenate(v)) for v in zip(*self.memory)]
        total = 0.
        for _ in range(steps):
            j = self.rng.integers(len(z), size=batch)
            pr = distribution(self.net(z[j]), q[j])
            loss = likelihood(self.method, pr, iy[j], cy[j], a[j])
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            total += float(loss.detach())
        return total / steps

    def predict(self, x, prior):
        with torch.no_grad():
            return distribution(self.net(torch.from_numpy(x)), torch.from_numpy(prior)).numpy()
