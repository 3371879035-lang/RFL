"""Factual training targets. Every stored row belongs to one real root; no simulator behind this interface."""
import numpy as np
from learner407 import design
L=60;M=6
def symbol(v):
 c,u,g=map(int,v);return (c*5+u+2)*3+g+1
def rfeat(tr,g):
 obs=np.tanh(np.asarray([v[0][1:9] for v in tr],float)/4.);ac=np.array([v[2] for v in tr],int)
 return np.r_[float(g!=1),len(tr)/18,obs[4],obs[-1],obs.mean(0),obs.std(0),np.bincount(ac,minlength=4)[:4]/len(ac)]
def record(rt,tr,g,opts,arr):
 X=design(tr,g,opts);Y=np.asarray(arr,dtype=np.int8);return (rt,rfeat(tr,g),X,Y)
def labels(Y):
 # Shapes roots,tapes,edits,receipt. Disjoint diagnostic and value tapes.
 Z=(Y[:,:3,:,0]*5+Y[:,:3,:,1]+2)*3+Y[:,:3,:,2]+1
 prob=np.eye(L)[Z].mean(1)
 u=Y[:,3:,:,1].astype(float);v=np.zeros_like(u[:,0])
 for i in range(4):
  for j in range(i):v+=((u[:,i]+u[:,j])>0)*(u.sum(1)-u[:,i]-u[:,j])/12
 return prob,v
class HistoryFit:
 def __init__(self):
  self.A=6*np.eye(81);self.B=np.zeros((81,L+1));self.w=np.zeros_like(self.B);self.h=[]
 def add(self,rows):
  if not rows:return
  self.h.extend(rows);X=np.stack([z[2] for z in rows]).reshape(-1,81);F,V=labels(np.stack([z[3] for z in rows]));T=np.concatenate([F,V[:,:,None]],2).reshape(-1,L+1)
  self.A+=X.T@X/M;self.B+=X.T@T/M;self.w=np.linalg.solve(self.A,self.B)
 def save(self,path):
  ids,R,X,Y=map(np.stack,zip(*self.h))
  with open(path,'xb') as f:np.savez_compressed(f,ids=ids,R=R,X=X,Y=Y,w=self.w,A=self.A,B=self.B)

