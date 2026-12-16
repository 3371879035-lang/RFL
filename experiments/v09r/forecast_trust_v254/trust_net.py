"""Frozen two-source readout. Public full action plans and actually observed terminals only."""
from functools import lru_cache
from pathlib import Path
import math,sys
import numpy as np
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
V253=HERE.parent/"conditional_sharing_v253"
sys.path.insert(0,str(V253))
import network as v253
from network import copy_memory,core
POL=("ordinary","transfer","direct","fixed_half","score_local","score_shared","link","roundrobin_local")
class TrustNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.structure=v253.SharingNet("independent_cells")
        self.structure.load_state_dict(torch.load(V253/"run1/independent_cells.pt",map_location="cpu",weights_only=True))
        self.requires_grad_(False);self.eval()
    def forward(self,f):
        # Each row is one currently executable plan. All scores exist BEFORE selection.
        t,d,j,l,g,b=f.unbind(1)
        return torch.stack((j,t,d,(t+d)/2,d+l*(t-d),d+g*(t-d),d+b*(j-d)),dim=1)

@lru_cache(maxsize=64)
def factorials(size):
    return np.array([math.lgamma(k+1) for k in range(size)],dtype=np.float64)
@lru_cache(maxsize=256)
def beta_means(n):
    return (np.arange(n+1,dtype=np.float64)+1)/(n+2)
def scored_update(q,lt,ld):
    x=beta_means(len(q)-1);out=np.zeros(len(q)+1)
    out[1:]=q*x*lt;out[:-1]+=q*(1.-x)*ld
    out/=out.sum()
    return out,float(out@beta_means(len(out)-1))
def lognorm(x):
    m=x.max(axis=-1,keepdims=True)
    return (m+np.log(np.exp(x-m).sum(axis=-1,keepdims=True))).squeeze(-1)

class EvidenceMemory:
    def __init__(self,net):
        self.net=net;self.base=v253.CellMemory(net.structure)
        self.n=np.zeros(16,dtype=np.int64);self.s=self.n.copy()
        self.local=[np.ones(1) for _ in range(16)];self.lmean=np.full(16,.5)
        self.shared=np.ones(1);self.gmean=.5
    def fork(self):
        m=object.__new__(type(self));m.net=self.net;m.base=copy_memory(self.base)
        m.n=self.n.copy();m.s=self.s.copy()
        # Probability vectors are replaced, never changed in place.
        m.local=self.local.copy();m.lmean=self.lmean.copy();m.shared=self.shared;m.gmean=self.gmean
        return m
    def predict(self,plans):
        a=np.asarray(plans,dtype=np.int64);m=self.base;h=m.h;g=m.b[a]
        s=m.s[h,g];n=m.n[h,g];sa=self.s[a,None];na=self.n[a,None]
        k=factorials(1<<(m.num_real+2).bit_length())
        lb=lambda s,n:k[s]+k[n-s]-k[n+1]
        lw=m.logw[None,:]+(lb(s-sa,n-na)-lb(s,n))
        z_without=lognorm(lw);wh=np.exp(lw-z_without[:,None])
        t=(wh*((1.+s-sa)/(2.+n-na))).sum(axis=1)
        d=((1.+sa)/(2.+na)).ravel()
        # V253's original chronological measurement, not a rounded approximation.
        j=m.prediction()[2][a]
        logbf=lognorm(m.logw)-z_without-lb(sa,na).ravel()
        b=np.exp(-np.logaddexp(0.,-logbf))
        f=np.column_stack((t,d,j,self.lmean[a],np.repeat(self.gmean,len(a)),b))
        return f,self.net(torch.from_numpy(f)).numpy()
    def observe(self,a,y,pre):
        # pre is the recorded pair for the executed plan, not a refit after seeing y.
        lt,ld=pre[:2] if y else 1.-pre[:2]
        self.local[a],self.lmean[a]=scored_update(self.local[a],lt,ld)
        self.shared,self.gmean=scored_update(self.shared,lt,ld)
        self.base.observe(a,y);self.n[a]+=1;self.s[a]+=int(y)
        return self.lmean[a],self.gmean

def winner(scores,u):
    v=np.round(scores,12);ii=np.flatnonzero(v==v.max())
    return int(ii[int(u*len(ii))])
