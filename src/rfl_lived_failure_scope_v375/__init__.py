"""Failure-conditioned discovery, prospectively paired scope estimation, and actual experiment choice."""
import numpy as np
from scipy.linalg import solve
D=43
def solve_pos(A,b):return solve(A,b,assume_a='pos',check_finite=False)
def score(x,p,w):return np.clip(p+x@w,-1,1)
def features(z,b,asked,s,margin):
    slot=(s[:,None]==np.arange(3,8))&asked[:,None]
    p=(1-2*b.astype(int))*margin
    # Ties use the exact deployed incumbent. No announcement is inferred for a no-read item.
    assert np.max(p,initial=0.)<1e-8
    x=np.column_stack((np.ones(len(b)),z[:,1:],2*b.astype(int)-1,asked,slot,p))
    assert x.shape[1]==D
    return x,np.minimum(p,0.)
class LS:
    def __init__(self):
        self.A=np.zeros((D,D));self.r=np.zeros(D)
    def add(self,x,e,w=1.):
        wx=x*np.broadcast_to(w,len(x))[:,None];self.A+=x.T@wx;self.r+=wx.T@e
    def head(self,lam):
        return fit(self.A,self.r,lam)
def fit(A,b,lam):
    pen=lam*(.02+np.diag(A)/max(1,A[0,0]))
    return solve_pos(A+np.diag(pen),b)
class Memory:
    def __init__(self,r=8,cr=1):
        self.r=r;self.cr=cr;self.fail=LS();self.map=LS();self.chk=LS();self.gram=np.zeros((D,D));self.cross=np.zeros(D)
    def pairs(self,x,e,w):
        # x[0] and x[1] are the two members, not the two feasible actions.
        self.chk.add(x.reshape(-1,D),e.ravel(),np.repeat(w,2))
        dx=x[:,0]-x[:,1];de=e[:,0]-e[:,1];wx=w[:,None]*dx
        self.gram+=dx.T@wx;self.cross+=wx.T@de
    def weights(self,priorF=None):
        F=self.fail.head(self.r) if priorF is None else priorF
        P=self.map.head(self.r);ct=self.chk.A[0];n=ct[0];r=self.chk.r[0]
        def cal(V):
            g=solve_pos(V.T@self.gram@V+self.cr*np.eye(V.shape[1]),V.T@self.cross)
            w=V@g;w=w.copy();w[0]+=(r-ct@w)/(n+self.r)
            return w,g
        F0=F.copy();P0=P.copy();F0[0]=0;P0[0]=0
        w,g=cal(np.column_stack((F0,P0)));npw,_=cal(P0[:,None]);pool=np.zeros(D);pool[0]=r/(n+self.r)
        dr=fit(self.chk.A+self.map.A,self.chk.r+self.map.r,self.r)
        return dict(scope=w,no_failure=npw,raw_failure=F,pros=P,pooled=pool,direct=dr,gamma=g)
def tastes(x,p,w):
    return np.column_stack([score(x,p,w[key]) for key in ('raw_failure','pros','scope','pooled')])
def pairs(x,forecast,coins,B,active):
    # Separate uniform coins for entry, matching tie, block ordering and weighted draw.
    n=len(x);order=np.argsort(coins[0],kind='stable')[:2*(n//2)];m=len(order)//2
    if m==0:return np.empty((0,2),int),np.zeros(0),np.zeros(0)
    if active:
        d=forecast[:,[0,2]]-forecast[:,[1,3]];core=d[order];val,vec=np.linalg.eigh(core.T@core-np.outer(core.sum(0),core.mean(0)))
        key=d@vec[:,-1];rank=order[np.lexsort((coins[1,order],key[order]))]
        left=list(rank[:m]);right=rank[m:];right=right[np.argsort(coins[1,right],kind='stable')]
        xx=x[:,1:];xx=(xx-xx[order].mean(0))/np.sqrt(.02+xx[order].var(0));z=key-key[order].mean()
        xx-=z[:,None]*(z[order]@xx[order])/(1e-10+z[order]@z[order])
        line=[]
        for j in right:
            others=np.asarray(left);cost=np.sum((xx[others]-xx[j])**2,axis=1)
            idx=int(np.lexsort((coins[1,others],cost))[0]);line.append((j,left.pop(idx)))
        a=np.array(line,int);need=np.max(abs(d[a[:,0]]-d[a[:,1]]),axis=1)
    else:
        a=order.reshape(-1,2);need=np.zeros(m)
    ix=np.argsort(coins[2,a[:,0]],kind='stable');sel=[];prob=[]
    for ids in np.array_split(ix,min(B,m)):
        v=need[ids];pr=np.full(len(ids),1./len(ids))
        if active and v.sum()>1e-12:pr=.5*pr+.5*v/v.sum()
        u=float(coins[3,a[ids[0],0]]);k=min(np.searchsorted(np.cumsum(pr),u,side='right'),len(ids)-1)
        sel.append(ids[k]);prob.append(pr[k])
    take=np.asarray(sel);return a[take],np.asarray(prob)*(2*m/n),need[take]
