"""Policy uses only publicly acquired receipts and empirical response priors. No root, law, true episode or unseen alternate enters these objects."""
from bank441 import *
class Expert:
 def __init__(self,task,k,w=None,n=None):
  self.task=task;self.k=k;self.w=task[0].copy() if w is None else w;self.n=np.zeros((NQ,NZ)) if n is None else n;self.den=k+self.n.sum(1);self.r=(k*task[1]+self.n[None])/self.den[None,:,None];self.m=np.einsum('i,iqz->qz',self.w,self.r);self.c=self.w@task[2]
 def updated(self,q,z):
  w=self.w*self.r[:,q,z];w/=w.sum();n=self.n.copy();n[q,z]+=1;return Expert(self.task,self.k,w,n)
class Belief:
 def __init__(self,old,now,rho,adapt=True):
  self.e=(old,now);self.rho=float(rho);self.adapt=adapt
 def both(self,q):return np.stack([e.m[q] for e in self.e])
 def forecast(self,q):
  a,b=self.both(q);return self.rho*a+(1-self.rho)*b
 def read(self,q,z):
  p=self.both(q)[:,z];r=self.rho;new=r*p[0]/(r*p[0]+(1-r)*p[1]) if self.adapt else r
  return Belief(self.e[0].updated(q,z),self.e[1].updated(q,z),new,self.adapt)
 def gain(self,inc,v):
  if v==inc:return 0.
  return float(self.forecast(fullq(inc,v))@VAL*sg(inc,v))
 def observation(self,q,z):
  p=self.both(q);return dict(q=int(q),z=int(z),before=self.rho,old_p=float(p[0,z]),fresh_p=float(p[1,z]),predict=float(self.forecast(q)[z]),tv=float(abs(p[0]-p[1]).sum()/2),modes=[int(a.argmax()) for a in p])
 def scores(self,inc,paid,questions,timed=True):
  # For each possible optional observation, integrate the independent full confirmation and the subsequent retained policy. Same posterior calculation as the real executor.
  es=self.e;ww=np.stack([e.w for e in es]);ws=np.array([self.rho,1-self.rho]);C=np.stack([e.task[2] for e in es]);results={}
  fdata={}
  for v in range(4):
   if v==inc:continue
   f=fullq(inc,v);ss=sg(inc,v);rr=np.stack([e.r[:,f,:] for e in es]);df=np.array([e.den[f] for e in es])[:,None,None];mu=rr@VAL;fdata[v]=(f,ss,rr,df,mu)
  for q in questions:
   if q<0:lw=ww[:,None,:];ms=np.ones((2,1));pqcost=0.;oo=np.array([0])
   else:
    Kz=NC if q<4 else NZ;lt=np.stack([e.r[:,q,:Kz].T for e in es]);raw=lt*ww[:,None,:];ms=raw.sum(-1);lw=raw/ms[...,None];pqcost=sum(ws[i]*es[i].c[q] for i in (0,1));oo=np.arange(Kz)
   m=ws@ms;al=ws[:,None]*ms/m if self.adapt else np.broadcast_to(ws[:,None],ms.shape);vals=[]
   for v,(f,sign,rf,df,mu) in fdata.items():
    Z=lw@rf;U=lw@(rf*mu[:,:,None])
    if q==f:
     I=np.eye(NZ)[oo][None];d0=VAL[oo][None,:,None]+VAL[None,None,:];E=(lw@mu[...,None]);PP=(df*Z+I)/(df+1);NN=(df*df*U+df*Z*d0+I*(df*E+d0))/((df+1)*(df+2))
    else:PP=Z;NN=(df*U+Z*VAL)/(df+1)
    pp=(al[:,:,None]*PP).sum(0)
    if self.adapt:weighted=(al[:,:,None]*NN).sum(0)*sign
    else:weighted=pp*(al[:,:,None]*np.divide(NN,PP,out=np.zeros_like(NN),where=PP>0)).sum(0)*sign
    val=np.maximum(0,weighted).sum(1);price=(al*(lw@C[:,:,f:f+1]).squeeze(-1)).sum(0)
    if timed:val*=np.maximum(0,1-(paid+pqcost+price)/B)
    vals.append(val)
   mat=np.array(vals);vid=np.array(list(fdata));vi=mat.argmax(0);total=float(m@mat.max(0))
   results[q]=dict(value=total,cost=float(pqcost),nom=vid[vi].tolist(),m=m.tolist())
  return results
 def choose(self,inc,paid,qs,timed=True):
  res=self.scores(inc,paid,qs,timed);q=min(qs,key=lambda j:(-res[j]['value'],res[j]['cost'],j));return q,res
 def nominate(self,inc,paid,timed=True):
  return int(self.scores(inc,paid,[-1],timed)[-1]['nom'][0])
def single(ex):return Belief(ex,ex,1.)
SOURCE=(4,5,6,4,5,6);COMMON=fullq(0,3)
def history_start(L,x,k):return Expert(L.task(x),k)
def mode(old,fresh,rho,nm):
 return Belief(old,fresh,1. if nm=='pool' else 0. if nm=='fresh' else rho,nm not in ('fixed','fixed_same'))
def allowed(nm):
 return list(range(4,10)) if nm=='whole_again' else [-1,*range(4,10)] if nm=='ordinary' else [-1,*range(10)]

