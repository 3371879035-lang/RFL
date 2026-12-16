"""Scope beliefs from real predictive evidence. No game rules, causes or oracle action labels."""
import numpy as np
from scipy.special import logsumexp, expit, softmax
from rfl_contestable_incumbent_v367 import fit

pairs=np.array([(a,b) for a in range(3) for b in range(3) if a!=b])
mult=np.r_[3,np.repeat(6,96)]
family=np.repeat(np.arange(len(mult)),mult)
prior=np.r_[.5,np.repeat(.5/96,96)]
V=np.array([-1.,0.,1.])
def thresholds(h):return np.quantile(h[:,1:],(.25,.50,.75),axis=0).T
def assignments(h,th):
    side=(h[:,1:,None]>th).reshape(len(h),96)
    both=np.where(side[:,:,None],pairs[:,1],pairs[:,0])
    return np.column_stack((np.tile([0,1,2],(len(h),1)),both.reshape(len(h),-1))).astype('uint8')
def experts(h,l,w):
    return np.stack([softmax(l+h@w[j],axis=1) for j in (0,3,2)],axis=1)
def fresh():return np.log(prior),0.
def marginal(lp,L):
    s=lp[family]-np.log(mult[family])+L;ev=logsumexp(s);return np.exp(s-ev),ev
def infer(L,mem):
    cold,zc=marginal(np.log(prior),L);shared,zs=marginal(mem[0],L);odds=mem[1]+zs-zc;w=expit(odds)*shared+expit(-odds)*cold
    lp=mem[0][family]-np.log(mult[family])+L-zs
    nextmem=np.array([logsumexp(lp[family==s]) for s in range(len(mult))]),float(odds)
    return w,cold,softmax(L[:3]),nextmem
def online(L,mem):
    cold,zc=marginal(np.log(prior),L);sh,zs=marginal(mem[0],L);g=expit(mem[1]+zs-zc);return g*sh+(1-g)*cold
def shares(a,w):return np.column_stack([np.einsum('ij,j->i',a==e,w) for e in range(3)])
def forecast(a,e,w):
    g=shares(a,w);return np.einsum('ie,iey->iy',g,e),g
def info(g,e):
    p=np.einsum('ie,iey->iy',g,e)
    return np.maximum(0.,np.sum(g[:,:,None]*e*(np.log(e)-np.log(p[:,None,:])),axis=(1,2)))
def lottery(distribution,coin):
    c=np.cumsum(distribution);c[-1]=1.;return int(np.searchsorted(c,coin,side='right'))
def qdist(method,g,e):
    n=len(e);base=np.full(n,1/n)
    if method=='random':return base
    ig=info(g if method=='adaptive' else np.full((n,3),1/3),e)
    return .5*base+.5*ig/ig.sum() if ig.sum()>1e-13 else base
def feature(h,center,radius):return np.column_stack((np.ones(len(h)),(h[:,1:]-center)/radius))
def residual(f,p0,orig,u,wt,lam):
    return fit(f,np.log(p0),np.zeros((f.shape[1],3)),orig,u,wt,lam)
def revise(f,p0,w):return softmax(np.log(p0)+f@w,axis=1)
def score_pred(p,y):
    return -np.log(p[np.arange(len(y)),y]),np.square(p-np.eye(3)[y]).sum(1)
def wrong_book(z,goal,eligible,gen):
    ix=np.arange(len(eligible))
    for o in (False,True):
        for g in np.unique(goal):
            subset=gen.permutation(np.flatnonzero(eligible&(z==o)&(goal==g)));ix[subset]=np.roll(subset,1)
    return ix
