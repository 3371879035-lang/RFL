"""Learn proposal consequences from one paid action per reached practice site."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def by_action(x, a):
    z = x.copy()
    z[:,76:80] = np.eye(4,dtype='f')[a]
    return z

def expectation(p):
    return p[...,2]-p[...,0]

def ambiguity(p):
    parts = p[...,(0,2)]
    nonzero = parts.sum(-1,keepdims=True)
    return -(parts*np.log(np.maximum(parts/np.maximum(nonzero,1e-12),1e-12))).sum(-1)

def nominate(value, nominal, reference, excluded=None):
    q = value.copy()
    j = np.arange(len(q))
    q[j,nominal] = -np.inf
    if excluded is not None:
        q[j,excluded] = -np.inf
    a = q.argmax(1)
    return np.where(q[j,reference]==q[j,a],reference,a)

def order_trial(priority, nominal, rng):
    legal = [i for i in rng.permutation(4).tolist() if i!=nominal]
    favorite = max(legal,key=lambda a:priority[a])
    uniform = int(rng.choice(legal))
    diffuse = bool(rng.integers(2))
    chosen = uniform if diffuse else favorite
    return dict(order=legal,fav=favorite,uniform=uniform,diffuse=diffuse,A=chosen,U=uniform,
                w=.5 if chosen==favorite else 2.)

class Learner:
    def __init__(self,seed,lr):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(90,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
        self.opt = torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng = np.random.default_rng(seed+183)
        self.memory = []

    def learn(self,x,a,y,w,steps,batch):
        self.memory.append((by_action(x,a),y,w))
        z,out,wt = [torch.from_numpy(np.concatenate(k)) for k in zip(*self.memory)]
        total = 0.
        for _ in range(steps):
            j = self.rng.integers(len(out),size=batch)
            loss = (F.cross_entropy(self.net(z[j]),out[j]+1,reduction='none')*wt[j]).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            total += float(loss.detach())
        return total/steps

    def predict(self,x):
        z = by_action(np.repeat(x,4,axis=0),np.tile(np.arange(4),len(x)))
        with torch.no_grad():
            return self.net(torch.from_numpy(z)).softmax(-1).numpy().reshape(-1,4,3)
