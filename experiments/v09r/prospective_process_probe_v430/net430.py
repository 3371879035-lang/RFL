"""Lightweight NumPy inference; no public identifiers or true future class in an agent input. Three labelled rows are hypothetical predictions."""
from pathlib import Path
import numpy as np
P30=Path(__file__).resolve().parent
EYE=np.eye(80,dtype=np.float32);keys=np.arange(80)
CB=np.vstack([np.column_stack([np.eye(4)[keys%16//4],np.eye(4)[keys%4],np.eye(5)[keys//16],np.ones(80)]),np.zeros(14)]).astype('float32')
CL=np.eye(3,dtype='float32')
def design(E,g,q,d,z8,z9,k):
 n=len(k);return np.column_stack((E,np.asarray(g)==1,q,d,CB[z8],CB[z9],CL[k])).astype('float32')
class Net:
 def __init__(self,p=None):
  with np.load(p if p is not None else P30/'fit'/'network.npz') as x:self.__dict__.update(dict(x))
 def standardized(self,e):return (np.asarray(e,dtype=np.float32)-self.mu)/self.scale
 def run(self,x):
  h=np.maximum(0,x@self.W1+self.b1);h=np.maximum(0,h@self.W2+self.b2);log=(h@self.W3+self.b3).reshape(-1,24,4).astype(float);v=np.exp(log-log.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
 def tables(self,e,g,q,d,z8,z9):
  z8,z9=np.broadcast_arrays(np.atleast_1d(z8),np.atleast_1d(z9));n=z8.size;u=np.ones(n*3,dtype=int);x=design(np.broadcast_to(self.standardized(e),(3*n,len(e))),g*u,q*u,d*u,np.repeat(z8,3),np.repeat(z9,3),np.tile(np.arange(3),n));return self.run(x).reshape(n,3,24,4)
def choose_read(net,e,g,q,d,b,loc,rand):
 # Full set of physically possible receipt columns given the already run original's endpoint.
 p=loc.pk[:,None]*loc.l[d];zs=np.flatnonzero((keys%16//4==b)&(p.sum(0)>0));joint=p[:,zs].T.copy();joint/=joint.sum();L=net.tables(e,g,q,d,zs,80)
 jmass=joint[:,:,None,None]*L[:,:,:,:3];pooled=jmass.sum(1);pv=pooled/pooled.sum(-1,keepdims=True);lk=L[:,:,:,:3]/L[:,:,:,:3].sum(-1,keepdims=True)
 sc=np.sum(jmass*(np.log(lk)-np.log(pv[:,None])),axis=(0,1,3));sc=np.maximum(sc,0.);j=int(np.argmax(sc))
 pr=joint.sum(0);marg=np.einsum('zk,zkfm->kfm',joint/pr[None,:],L)
 def pred(f):return dict(j=int(f),conditional_information=float(sc[f]),by_K=marg[:,f].tolist(),at_each_z8=L[:,:,f,:].tolist())
 return dict(base=int(b),route=int(d),prior_K_given_original=pr.tolist(),receipt_codes=zs.tolist(),choice=pred(j),random=pred(rand),scores=sc.tolist())
def conditional_logs(L,m):
 if m==3:return np.zeros(3)
 p=np.asarray(L)[:,:3];return np.log(p[:,m]/p.sum(1))
def apply_process(oldp,u,base,ell,scale):
 p=np.asarray(oldp);lg=np.log(p)+scale*np.asarray(ell);w=np.exp(lg-lg.max());w/=w.sum()
 # Missing or explicitly masked is exactly the old result, even at a zero decision threshold.
 if scale==0 or np.all(ell==ell[0]):w=p.copy()
 shift=float((w-p)@u);val=base+shift;return dict(p=w.tolist(),change=shift,value=float(val),keep=int(val>0))
