"""Conditional, physically tested revision of a candidate, not just a gate on it."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def inputs(x,b,anchor):
    xx=x.copy()
    xx[:,76:80]=np.eye(4,dtype='f')[b]
    return np.column_stack((xx,anchor)).astype('f')

def value(p):
    return p[...,2]-p[...,0]

def soften(v):
    z=np.exp(v-v.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

def grid(h,old,prior,b):
    anchor=soften(h[:,:3]+np.log(np.maximum(old,1e-9)))
    conditional=soften(h[:,3:].reshape(-1,4,3,3)+np.log(np.maximum(prior,1e-9))[:,:,None,:])
    result=np.einsum('ny,nayc->nac',anchor,conditional)
    result[np.arange(len(b)),b]=anchor
    gain=np.einsum('ny,nay->na',anchor[:,:2],conditional[:,:,:2,2])
    return anchor,result,gain

def offers(p,nom,b):
    a=np.arange(len(b))
    merit=p[:,:,2].copy()
    merit[a,nom]=-np.inf
    best=merit.argmax(1)
    return np.where(merit[a,b]==merit[a,best],b,best)

def plans(cohort,g,n,b,gain,frozen,rng):
    groups=defaultdict(list)
    for j in rng.permutation(len(g)).tolist():
        groups[int(cohort[j]),int(g[j])].append(j)
    rows=[]
    for k in sorted(groups):
        members=groups[k]
        for j in range(0,len(members),2):
            sites=members[j:j+2]
            q=int(rng.choice(sites))
            order=[a for a in rng.permutation(4).tolist() if a not in (n[q],b[q])]
            fave=max(order,key=lambda a:gain[q,a])
            old=max(order,key=lambda a:frozen[q,a])
            u=int(rng.choice(order))
            diffuse=bool(rng.integers(2))
            r=u if diffuse else fave
            rows.append(dict(sites=sites,at=q,b=int(b[q]),order=order,favorite=fave,frozen=old,
                             R=r,U=u,diffuse=diffuse,w=2/3 if r==fave else 2.))
    return rows

def matching(cohort,picks,rates,order):
    out={a:np.zeros(len(cohort),dtype=bool) for a in ('RFm','Um')}
    for kind in (0,1):
        sites=order[cohort[order]==kind]
        n=int(picks[sites].sum())
        for arm in out:
            out[arm][sites[np.argsort(-rates[arm][sites],kind='stable')][:n]]=True
    return out

class Learner:
    def __init__(self,seed,lr):
        torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(93,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,39))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.0001)
        self.rng=np.random.default_rng(seed+253)
        self.memory=[]

    def fit(self,x,old,prior,move,y0,y1,w,steps,batch):
        self.memory.append((x,np.log(np.maximum(old,1e-9)),np.log(np.maximum(prior,1e-9)),move,y0,y1,w))
        xx,op,p,a,first,next_,weight=[torch.from_numpy(np.concatenate(v)) for v in zip(*self.memory)]
        k=torch.arange(batch)
        total=0.
        for _ in range(steps):
            j=self.rng.integers(len(a),size=batch)
            h=self.net(xx[j])
            oldlabel=first[j]+1
            base=F.cross_entropy(h[:,:3]+op[j],oldlabel)
            used=h[:,3:].reshape(-1,4,3,3)[k,a[j],oldlabel]+p[j,a[j]]
            cmp=(F.cross_entropy(used,next_[j]+1,reduction='none')*weight[j]).mean()
            loss=base+cmp
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            total+=float(loss.detach())
        return total/steps

    def predict(self,x,old,prior,b):
        with torch.no_grad():
            h=self.net(torch.from_numpy(x)).numpy()
        return grid(h,old,prior,b)
