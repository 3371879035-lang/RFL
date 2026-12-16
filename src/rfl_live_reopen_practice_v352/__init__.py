"""Learn when a real post-decline opportunity justifies a single suggestion."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VIEWS = ('H', 'X', 'L')
SIGNED = np.array([-1., 0., 1.])

def receipt(step):
    return (step.at.action, step.made, step.heat-step.at.x[1], int(step.damaged), int(step.missed))

def inputs(raw, hidden, goals, challenger, cohort, observed, view):
    eye = np.eye(4, dtype='f')
    visible = raw[:, :26].copy()
    if view == 'H':
        visible[:, 15:] = 0
    local = np.zeros((len(raw), 8), dtype='f')
    if view == 'L':
        q = np.asarray(observed)
        local = np.column_stack((eye[q[:,0]], q[:,1]/3., np.tanh(q[:,2]/4.), q[:,3], q[:,4]))
    return np.column_stack((visible, hidden, goals==1, goals==2, eye[challenger],
                            cohort==0, cohort==1, local)).astype('f')

def score(probs):
    return probs[...,2] - probs[...,0]

def match(groups, choices, ratings, frac, perm):
    """Same authorized roots and count within each origin; no terminal argument."""
    out = {k: np.zeros(len(groups), dtype=bool) for k in ('Hmatch','Xmatch','R','H12','X12','L12','R12')}
    for origin in (0,1):
        js = perm[groups[perm]==origin]
        n = int(choices[js].sum())
        k = int(len(js)*frac)
        for dest, src, take in (('Hmatch','H',n),('Xmatch','X',n),('H12','H',k),('X12','X',k),('L12','L',k)):
            order = js[np.argsort(-ratings[src][js], kind='stable')]
            out[dest][order[:take]] = True
        out['R'][js[:n]] = True
        out['R12'][js[:k]] = True
    return out

class Learner:
    def __init__(self, seed, lr):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(90,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
        self.opt = torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng = np.random.default_rng(seed+171)
        self.memory = []

    def learn(self,x,y,updates,batch):
        self.memory.append((x,y))
        fx,ty = [torch.from_numpy(np.concatenate(z)) for z in zip(*self.memory)]
        losses = 0.
        for _ in range(updates):
            j = self.rng.integers(len(ty),size=batch)
            loss = F.cross_entropy(self.net(fx[j]),ty[j]+1)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            losses += float(loss.detach())
        return losses/updates

    def predict(self,x):
        with torch.no_grad():
            return self.net(torch.from_numpy(x)).softmax(-1).numpy()
