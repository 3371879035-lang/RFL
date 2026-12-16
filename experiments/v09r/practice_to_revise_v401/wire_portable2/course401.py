"""Deployment and encoding of actual observed histories. No torch, truth or simulator import."""
import numpy as np
from pathlib import Path
def oh(a,n=4):return np.eye(n,dtype='f')[a]
def ctx(frame,e,g,previous,delivered,prior,raw):
 return np.r_[np.arcsinh(frame[:9])/2,oh(frame[9]),oh(e),g==1,g==2,oh(previous),oh(delivered),prior,raw].astype('f')
def node(tr,sub,i):
 if i>=len(tr):return np.zeros(22,'f')
 o,n,d=tr[i];return np.r_[1,np.arcsinh(o)/2,oh(n),oh(sub[i]),oh(d)].astype('f')
SPAN=9;D=45
def course(z,y,cut):
 # z,y: (public frames, submitted requests) of two experiments already done
 F=np.zeros((SPAN,D),'f');tz,sz=z;ty,sy=y
 for i in range(cut,max(len(tz),len(ty))):
  f=node(tz,sz,i);v=node(ty,sy,i);F[i-cut]=np.r_[f,v,(i-cut+1)/SPAN]
 return F
def measured(l,r,dy,cut):
 t=next((i for i,(a,b) in enumerate(zip(l,r)) if a[2]!=b[2]),None)
 if t is None:assert l==r and dy==0
 return np.array([dy,t is not None,t is not None and t>cut],'f')
def passive(l,r,dy,cut):return np.array([dy,measured(l,r,dy,cut)[1],(len(l)-len(r))/SPAN],'f')
def actions(n):return [a for a in (0,1,2,3,5) if a!=n]
def key(g,n,q,p,obs):return (int(g),int(n),int(q),int(p),*map(int,obs))
def problem(x,q,p,known,obs,cf,mode):
 return np.r_[x,oh(q,6),oh(p,6),known,obs if mode!='unread' else [0]*3,cf if mode!='unread' else [0]*3].astype('f')
class PathReader:
 def __init__(self,weights,mode):self.W=weights;self.mode=mode
 @classmethod
 def load(cls,folder,mode):return cls(dict(np.load(Path(folder)/(mode+'.npz'))),mode)
 def linear(self,k,x):return x@self.W[k+'.weight'].T+self.W[k+'.bias']
 def predict(self,x,q,opts,known,obs,cf,z1,z2,prior):
  v=np.stack([problem(x,q,p,known,obs,cf,self.mode) for p in opts]);e=np.tanh(self.linear('enc',v));outs=[]
  for z in (z1,z2):
   if self.mode!='process':z=np.zeros_like(z)
   mask=z[:,-1]>0;zv=np.tanh(self.linear('time',z));aq=self.linear('att',e);score=(aq@zv.T)/np.sqrt(zv.shape[-1]);score[:,~mask]=-1e4;alpha=np.exp(score-score.max(axis=1,keepdims=True))*mask;alpha/=np.maximum(alpha.sum(1,keepdims=True),1.);avg=(zv*mask[:,None]).sum(0)/max(1,mask.sum());outs.extend([alpha@zv,np.tile(avg,(len(opts),1))])
  h=np.tanh(self.linear('mix',np.column_stack([e,*outs])));y=self.linear('out',h);return np.stack([prior[np.asarray(opts)]+2*np.tanh(y[:,0]),1/(1+np.exp(-y[:,1])),np.tanh(y[:,2])],1)
class PastPaths:
 def __init__(self,table):self.T=table
 def lookup(self,g,n,q,p,obs,x,root):
  k=key(g,n,q,p,obs);items=self.T.get(k)
  if items is None:return None
  X,R,S=items;ok=np.flatnonzero(R!=root)
  if not len(ok):return None
  ii=ok[np.mean((X[ok]-x)**2,axis=1).argmin()];return int(R[ii]),S[ii]
