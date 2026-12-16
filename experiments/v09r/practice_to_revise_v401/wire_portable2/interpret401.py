"""Learn how observations change competing practical hypotheses, using another actual suffix as target."""
import numpy as np
from policy401 import CLOSE,WAIT
class Observer:
 def __init__(self):self.S={};self.y={};self.b={};self.n={}
 def apply(self,key,f):
  w=self.b.get(key);return 0. if w is None else float(f@w)
 def train(self,key,rows,ys):
  F=np.atleast_2d(rows).astype(float);y=np.atleast_1d(ys);d=F.shape[1]
  if key not in self.S:self.S[key]=np.eye(d)*9.;self.y[key]=np.zeros(d);self.n[key]=0
  self.S[key]+=F.T@F;self.y[key]+=F.T@y;self.n[key]+=len(F)
 def seal(self):self.b={k:np.linalg.solve(v,self.y[k]) for k,v in self.S.items()}
def receipt(lhs,rhs,diff,cut):
 la,lb=lhs['tr'],rhs['tr'];ti=next((i for i,(v,w) in enumerate(zip(la,lb)) if v[2]!=w[2]),None)
 if ti is None:assert la==lb and diff==0
 return [int(diff),int(ti is not None),int(ti is not None and ti>cut)]
def choose(v,n):return max([4,5,*[a for a in range(4) if a!=n]],key=lambda a:v[a])
def estimate(reader,B,x,q,obs,method):
 w=B.w if method=='unread' else B.update(B.w,q,5,obs[0]);shift=B.values(w)-B.prior;dif=B.Y[:,q]-B.Y[:,5];mean=B.w@B.Y;q0=B.prior[q]-B.prior[5];dy,physical,late=obs if method!='unread' else (0,0,0);key='unread1' if method=='unread' else 'read1';v=B.prior.copy();fs={}
 for p in B.legal:
  if p==CLOSE:continue
  pred=B.prior[p];cov=B.w@((B.Y[:,p]-mean[p])*(dif-B.w@dif));ism=p==q;isw=p==5;t=x[87:96].argmax()/8;err=(dy-q0) if method!='unread' else 0
  f=np.array([1,pred,q0,ism,isw,t,x[77],max(B.prior[B.legal]),B.w@(B.Y[:,p]!=0),cov,shift[p],dy,err,physical,late,ism*err,isw*err,cov*err,physical*pred,dy*pred],float);fs[p]=f;v[p]=pred+(shift[p] if method=='history' else reader.apply(key,f))
 return v,w,fs
def confirm(reader,B,w,prior,v,p,read0,read1,method):
 if p==CLOSE:return 0.,np.zeros(18)
 dy,phy,late=read1 if method!='unread' else (0,0,0);d0,ph0,l0=read0 if method!='unread' else (0,0,0);nw=w if method=='unread' else B.update(w,p,CLOSE,dy);shift=B.values(nw)[p]-B.values(w)[p];isw=p==5;err=(dy-v[p]) if method!='unread' else 0.
 f=np.array([1,prior[p],v[p],isw,shift,dy,err,phy,late,d0,ph0,l0,dy*d0,phy*v[p],isw*err,abs(err),dy*isw,early_rank(prior,p)],float)
 return float(v[p]+(shift if method=='history' else reader.apply('unread2' if method=='unread' else 'read2',f))),f
def early_rank(v,p):return float(v[p]>=max(v))

