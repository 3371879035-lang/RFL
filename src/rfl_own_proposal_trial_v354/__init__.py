"""Revisable beliefs and matched practice for a model's own repair proposal."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def features(x,a,q):
    xx = x.copy()
    xx[:,76:80] = np.eye(4,dtype='f')[a]
    return np.column_stack((xx,q)).astype('f')

def net_value(p):
    return p[...,2]-p[...,0]

def need(p):
    parts = p[...,(0,2)]
    n = parts.sum(-1,keepdims=True)
    return -(parts*np.log(np.maximum(parts/np.maximum(n,1e-12),1e-12))).sum(-1)

def make_pairs(cohort,goals,planned,current,initial,rng):
    group = defaultdict(list)
    for j in rng.permutation(len(goals)).tolist():
        group[int(cohort[j]),int(goals[j])].append(j)
    rows = []
    desire,priority = net_value(current)>0.,need(current)
    old,base = net_value(initial)>0.,need(initial)
    for k in sorted(group):
        at = group[k]
        for j in range(0,len(at),2):
            sites = at[j:j+2]
            favorite = max(sites,key=lambda n:(desire[n],priority[n]))
            before = max(sites,key=lambda n:(old[n],base[n]))
            u = int(rng.choice(sites))
            diffuse = bool(rng.integers(2))
            f = u if diffuse else favorite
            w = 1. if len(sites)==1 else (2/3 if f==favorite else 2.)
            rows.append(dict(sites=sites,favorite=favorite,frozen=before,U=u,F=f,diffuse=diffuse,w=w,
                             moveU=int(planned[u]),moveF=int(planned[f])))
    return rows

def match(cohort,picks,ratings,order):
    out = {a:np.zeros(len(cohort),dtype=bool) for a in ('UM','ZM','RM')}
    for kind in (0,1):
        js = order[cohort[order]==kind]
        n = int(picks[js].sum())
        for a in ('U','Z'):
            order2 = js[np.argsort(-ratings[a][js],kind='stable')]
            out[a+'M'][order2[:n]] = True
        out['RM'][js[:n]] = True
    return out

class Learner:
    def __init__(self,seed,lr):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(93,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,3))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
        self.opt = torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng = np.random.default_rng(seed+241)
        self.memory = []

    def fit(self,x,prior,y,w,steps,batch):
        self.memory.append((x,np.log(np.maximum(prior,1e-9)),y,w))
        z,l,labels,weight = [torch.from_numpy(np.concatenate(z)) for z in zip(*self.memory)]
        total = 0.
        for _ in range(steps):
            j = self.rng.integers(len(labels),size=batch)
            loss = (F.cross_entropy(l[j]+self.net(z[j]),labels[j]+1,reduction='none')*weight[j]).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            total += float(loss.detach())
        return total/steps

    def predict(self,x,p):
        with torch.no_grad():
            v = self.net(torch.from_numpy(x))+torch.from_numpy(np.log(np.maximum(p,1e-9)))
            return v.softmax(-1).numpy()
