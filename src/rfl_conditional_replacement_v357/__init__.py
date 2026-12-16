"""Learn a conditional preference from the two offers actually executed together."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def context(x):
    return np.column_stack((x[:,:26],x[:,74:76],x[:,80:82],np.ones(len(x),dtype='f'))).astype('f')

def logits(p):
    a=np.clip(p[:,:,2],1e-6,1-1e-6)
    return (np.log(a)-np.log1p(-a)).astype('f')

class Preference(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixture=nn.Linear(31,1,bias=False)
        self.action=nn.Linear(31,4,bias=False)
        with torch.no_grad():
            self.mixture.weight.zero_()
            self.action.weight.zero_()

    def forward(self,x,old,new):
        w=self.mixture(x).sigmoid()
        return w*old+(1-w)*new+self.action(x)

def pick(scores,i,c):
    j=np.arange(len(i))
    return np.where(scores[j,c]>scores[j,i],c,i)

class Ranker:
    def __init__(self,lr,precision):
        self.net=Preference()
        self.opt=torch.optim.Adam(self.net.parameters(),lr=lr)
        self.precision=precision
        self.memory=[]

    def predict(self,x,left,right):
        with torch.no_grad():
            return self.net(*(torch.from_numpy(v) for v in (x,left,right))).numpy()

    def observe(self,x,left,right,a,b,ya,yb,steps):
        gooda,goodb=ya==1,yb==1
        z=gooda!=goodb
        if z.any():
            self.memory.append(tuple(v[z].copy() for v in (x,left,right,a,b,goodb.astype('f'))))
        if not self.memory:
            return dict(new=int(z.sum()),n=0,steps=0,loss=None)
        xx,h,k,aa,bb,y=[torch.from_numpy(np.concatenate(vals)) for vals in zip(*self.memory)]
        j=torch.arange(len(y))
        for _ in range(steps):
            s=self.net(xx,h,k)
            fit=F.binary_cross_entropy_with_logits(s[j,bb]-s[j,aa],y)
            penalty=sum(v.square().sum() for v in self.net.parameters())*self.precision/(2*len(y))
            loss=fit+penalty
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        return dict(new=int(z.sum()),n=len(y),steps=steps,loss=float(loss.detach()))

def purchases(i,c,k,t,u,rng):
    rows=[]
    for j,(a,b,n) in enumerate(zip(i.tolist(),c.tolist(),k.tolist())):
        draw=rng.random()
        if a!=b and draw<.75:
            alt=int(rng.choice([h for h in range(4) if h not in (a,n)]))
            rows.append(['pair',alt])
        elif a!=b or draw<.5:
            owner=int(rng.integers(4))
            move=int((a,b,t[j],u[j])[owner])
            rows.append(['check',owner,move])
        else:
            rows.append(['base'])
    return rows

def same_switches(i,c,t,cohort,g,order):
    w=i.copy()
    for co in (0,1):
        for goal in (1,2):
            pool=order[(i[order]!=c[order])&(cohort[order]==co)&(g[order]==goal)]
            n=int((i[pool]!=t[pool]).sum())
            w[pool[:n]]=c[pool[:n]]
    return w
