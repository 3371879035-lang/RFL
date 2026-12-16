"""Trainable ridge readout on paid evidence. No simulator."""
import numpy as np
def embed(net,root,px):
 w=net.w
 a=np.tanh(((root-w['rm'])/w['rs'])@w['rw']+w['rb']);r=np.tanh(a@w['rhw']+w['rhb']);p=np.tanh(((px[:2]-w['xm'])/w['xs'])@w['pw']+w['pb']);return r,p
def before(emb,c,inc,ps,ask,obs,du,j):
 rho,p=emb;c=np.asarray(c);pi=np.array(ask['pi']);o=obs[ask['channel']];post=pi*np.asarray(ask['L'])[:,o];post/=post.sum();pv=np.array(ask['V']);vs=post@pv
 base=[];mod=[]
 for h in (0,1):
  ot=1-h;match=int(j==h);inmatch=int(inc and h==0);mu=c[h,1]/max(1,c[h,0]);mh=c[ot,1]/max(1,c[ot,0]);ptest=int(ps==h)
  base.append(np.r_[1.,rho,p[h],inc,inmatch,h,match,ptest,ps==ot,c[h]/3,c[ot]/3,mu,mh,pi,post,np.eye(5)[du+2],np.eye(5)[o],np.eye(8)[ask['channel']],vs[h],vs[ot]])
  mod.append(np.r_[1.,match,inmatch,h,ptest,ps==ot,mu,mh,post[1+h],post[1+ot],vs[h],du/2,int(o==2 or o==4)])
 return np.array(base),np.array(mod)
def design(B,C,receipts):
 # M x 2 x D; 5 indicates outcome unavailable, not a zero signed consequence.
 codes=np.asarray(receipts,int);one=np.eye(6)[codes,:5];extra=(one[:,None,:,None]*C[None,:,None,:]).reshape(len(codes),2,-1)
 return np.concatenate((np.broadcast_to(B,(len(codes),*B.shape)),extra),axis=-1)
def choose(v,j,inc):
 K=0 if inc and v[0]>=0 else -1;best=v[0] if K==0 else 0.
 if v[j]>best:return j
 return K
class Reader:
 def __init__(self,path):
  with np.load(path,allow_pickle=False) as z:self.beta=z['beta']
 def value(self,B,C,receipt=None):
  code=5 if receipt is None else int(receipt)+2
  return design(B,C,[code])[0]@self.beta

