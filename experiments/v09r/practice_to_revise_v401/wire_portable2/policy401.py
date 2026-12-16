"""Deployment: numpy only. No recipient key, branch outcome, simulator state, or evaluator side channel."""
import numpy as np
N=137;CLOSE=4;WAIT=5
def nominal(X):return X[...,105:109].argmax(-1)
def legacy(X):
 raw=X[...,-6:];v=raw[...,:4]-raw[...,4:5];v=v.copy();np.put_along_axis(v,np.expand_dims(nominal(X),-1),0,axis=-1);return np.concatenate((v,np.zeros_like(raw[...,:1]),raw[...,5:6]),-1)
def pick(v,nom):
 z=np.array(v,copy=True);np.put_along_axis(z,np.expand_dims(nom,-1),-1e8,axis=-1);rank=np.array([4,5,0,1,2,3]);return rank[np.argmax(z[...,rank],-1)]
def plegacy(X):
 v=legacy(X);top=v[...,:4].argmax(-1);return np.where(np.max(v[...,:4],axis=-1)>np.maximum(0,v[...,5])+1e-8,top,WAIT)
def calcphi(X,V):
 X=np.atleast_2d(X);V=np.atleast_2d(V);lis=[];n=nominal(X);idx=np.arange(len(n));clock=X[:,87:96].argmax(1)/8.;g=X[:,77];e=X[:,83:87].argmax(1);did=X[:,113:117].argmax(1);a4=V[:,:4].copy();a4[idx,n]=-10.;top=a4.argmax(1);w=V[:,5];hi=a4[idx,top];runner=np.sort(a4,axis=1)[:,-2]
 for a in (0,1,2,3,5):
  v=V[:,a];isw=np.full_like(v,a==5);tp=(top==a).astype('f');ah=np.zeros((len(v),5),'f');ah[:,4 if a==5 else a]=1.
  lis.append(np.column_stack([np.ones_like(v),v,w,hi,hi-runner,v-w,tp,isw,tp*(hi-w),clock,g,did!=e,clock*v,tp*v,(did!=e)*v,*ah.T]))
 return np.stack(lis,1)
class Head:
 def __init__(self,m,sd,layers,beta=None):self.m=m;self.sd=sd;self.layers=layers;self.beta=beta
 def encode(self,X):
  z=(X-self.m)/self.sd
  for w,b in self.layers[:-1]:z=np.tanh(z@w.T+b)
  return z
 def raw(self,X):
  z=self.encode(X);w,b=self.layers[-1];y=z@w.T+b;prob=1/(1+np.exp(-np.clip(y[...,1:6],-30,30)));v=prob*(2*np.tanh(y[...,6:11]));v=np.concatenate([v[...,:4],np.zeros_like(v[...,:1]),v[...,4:5]],-1);np.put_along_axis(v,np.expand_dims(nominal(X),-1),0,axis=-1);return v
 def values(self,X):
  v=self.raw(X)
  if self.beta is not None:
   c=(calcphi(X,v)@self.beta).reshape(np.shape(v)[:-1]+(5,));v[..., [0,1,2,3,5]]+=c;np.put_along_axis(v,np.expand_dims(nominal(X),-1),0,axis=-1)
  return v
 def act(self,X):return pick(self.values(X),nominal(X))
 def direct(self):return Head(self.m,self.sd,self.layers)
class Chain:
 def __init__(self,heads=(),name='original'):self.heads=tuple(heads);self.name=name
 def step(self,X,depth=0):return self.heads[depth].act(X) if depth<len(self.heads) else plegacy(X)
 def values(self,X,depth=0):return self.heads[depth].values(X) if depth<len(self.heads) else legacy(X)
 def child(self,h,name):return Chain((h,*self.heads),name)
class Bank:
 def __init__(self,H,X,K,Y,T,limit=48):
  self.H=H;self.X=X;self.F=H.encode(X);self.sd=np.maximum(.18,self.F.std(0));self.keys=K;self.Y=Y;self.T=np.array(T);self.limit=limit
 def context(self,x,head):
  f=self.H.encode(x);c=np.flatnonzero(self.keys[:,6]==nominal(x));dd=np.mean(((self.F[c]-f)/self.sd)**2,axis=1);rank=c[np.argsort(dd,kind='stable')];roots=set();ix=[]
  for a in rank:
   rt=int(self.keys[a,1])
   if rt not in roots:
    ix.append(a);roots.add(rt)
    if len(ix)==self.limit:break
  if not ix:raise ValueError('No measured archived case with this nominal action.')
  ii=np.array(ix);d=np.mean(((self.F[ii]-f)/self.sd)**2,axis=1);w=np.exp(-3*(d-d.min()));w/=w.sum();return Belief(self.Y[ii],w,head.values(x).astype(float),self.T,int(nominal(x))),ii
class Belief:
 def __init__(self,Y,w,prior,T,n):
  self.Y,self.w,self.prior,self.T,self.n=Y,w,prior,T,n;self.legal=[a for a in range(4) if a!=n]+[4,5]
 def values(self,w):return self.prior+(w-self.w)@self.Y
 def update(self,w,a,b,dy):
  d=self.Y[:,a]-self.Y[:,b];like=self.T[d+2,dy+2];q=w*like;return q/q.sum()
 def plan(self,w):
  v=self.values(w);order=[4,5,*[a for a in range(4) if a!=self.n]];return max(order,key=lambda a:v[a])
 def query(self):
  old=max(self.prior[self.legal]);rr={}
  for a in self.legal:
   if a>=4:continue
   d=self.Y[:,a]-self.Y[:,5];p=self.w@self.T[d+2];mv=[];change=[]
   for y in range(-2,3):
    ww=self.update(self.w,a,5,y);v=self.values(ww)[self.legal];mv.append(max(v));change.append(np.sum((v-self.prior[self.legal])**2))
   rr[a]=(round(float(p@mv-old),10),round(float(p@change),10))
  return max(rr,key=rr.get),rr

