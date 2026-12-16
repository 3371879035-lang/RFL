import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Consequence(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('center',torch.zeros(36));self.register_buffer('scale',torch.ones(36))
        self.net=nn.Sequential(nn.Linear(36,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))
    def forward(self,x):return self.net((x-self.center)/self.scale)
    def loss(self,x,u):
        m,b=self(x).unbind(1);hit=(u!=0).float()
        return (F.binary_cross_entropy_with_logits(m,hit,reduction='none')+
                hit*F.binary_cross_entropy_with_logits(b,(u>0).float(),reduction='none')).mean()
    @torch.no_grad()
    def forecast(self,x):
        out=self(torch.as_tensor(x,dtype=torch.float32)).sigmoid().double().numpy()
        return out[:,0],out[:,0]*(2*out[:,1]-1)

def ask(method,a,rep,scores,m,t,scale,floor=.25,eta=.7):
    dis=(a!=a[:,:1]).any(1);n=len(a)
    if method=='random' or not dis.any():return np.full(n,1/n)
    equal=dis.astype(float)/dis.sum()
    if method=='dispute':return equal
    w=np.ones(len(rep))
    if method!='static':
        z=scores[rep]*eta/(scale*np.sqrt(1.+t));w=np.exp(z-z.max())
    g=(a[:,rep]@w)*((~a[:,rep])@w)
    if method in ('consequence','misbound'):
        mm=m.copy()
        if method=='misbound':mm[dis]=np.roll(m[dis],1)
        g*=mm
    return floor*equal+(1-floor)*g/g.sum() if g.sum() else equal

def account(actions,mu,j,u,q):
    d=actions.astype(int)-actions[:,:1].astype(int)
    forecast=d.T@mu
    return d[j]*(u/q),forecast+d[j]*((u-mu[j])/q),forecast
