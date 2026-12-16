"""Conditional evidence transfer on public state and one issued receipt; NumPy inference, no simulator."""
from pathlib import Path
import numpy as np
M=6
C=np.arange(60)//15; U=np.arange(60)//3%5-2; G=np.arange(60)%3-1
H=np.column_stack([C==0,C==2,C==3,U,G,abs(U),abs(G),(C==3)*U]).astype(float)
ROLES=('cross','self','common','sham','mask','direct3','old_cross','old_self','old_direct3','archive_cross','archive_self')
def sym(receipt):
 c,u,g=map(int,receipt);return (c*5+u+2)*3+g+1
def bfeat(x,m,p):
 return np.column_stack([x,p*8,m@H])
def markers(x,m):
 return np.column_stack([x[:,[1,2,4]],x[:,5:13],x[:,29:37]/np.sqrt(8),np.sqrt(m)])
def relation(x,m,v):
 # q first, the untested candidate a second; exchange candidate indexes without changing a prediction.
 same_source=np.einsum('qi,ai->qa',x[:,5:9],x[:,5:9]);same_dest=x[:,9:13]@x[:,9:13].T
 t=x[:,2];dt=t[None,:]-t[:,None];local=np.sqrt(((x[None,:,29:37]-x[:,None,29:37])**2).mean(-1))
 ov=np.sqrt(m)@np.sqrt(m).T;mu=m@H
 qq=lambda a:np.broadcast_to(a[:,None],(6,6));aa=lambda a:np.broadcast_to(a[None,:],(6,6))
 return np.stack([np.ones((6,6)),same_source,same_dest,dt==0,dt,abs(dt),dt>0,local,1-ov,8*(v[None,:]-v[:,None]),qq(mu[:,2]),aa(mu[:,2]),qq(t),aa(t)],axis=-1)
def core(z,d):
 # z: obs x H, d: obs x actions, output obs x actions x (1+H).
 return np.concatenate([(8*d)[...,None],np.broadcast_to(z[:,None,:],(*d.shape,z.shape[-1]))],axis=-1)
def interact(r,c):return (r[...,None]*c[...,None,:]).reshape(*c.shape[:-1],-1)
class Head:
 def __init__(self,path):
  with np.load(path,allow_pickle=False) as f:
   for key in ('base','own','other','common','library','memory_obs','memory_root'):setattr(self,key,f[key])
 def prior(self,x,m,p):return p+bfeat(x,m,p)@self.base
 def neighbor(self,x,m,q):
  mark=markers(x,m)[q];i=int(np.argmin(((self.library-mark)**2).sum(1)))
  return int(self.memory_obs[i]),int(self.memory_root[i])
 def tables(self,s,x,q):
  v=self.prior(x,s.marg,s.prior);o=s.joint[q]/s.marg[q,:,None]-s.prior
  r=relation(x,s.marg,s.prior)[q];c=core(H-s.marg[q]@H,o);f=interact(r[None,:,:],c)
  own=f[:,q]@self.own; selftab=np.broadcast_to(v,(60,6)).copy();selftab[:,q]+=own
  cross=v+f@self.other;cross[:,q]=selftab[:,q]
  common=v+c@self.common;common[:,q]=selftab[:,q]
  m,rid=self.neighbor(x,s.marg,q);sham=np.broadcast_to(cross[m],(60,6)).copy();sham[:,q]=selftab[:,q]
  return v,dict(cross=cross,self=selftab,common=common,sham=sham,mask=np.broadcast_to(v,(60,6))),m,rid
class Decision:
 def __init__(self,s,x,q,head,archive):
  self.q=q;v,tables,self.foil,self.donor=head.tables(s,x,q);self.v=v
  av,at,_,_=archive.tables(s,x,q);self.archv=av
  old=s.joint[q]/s.marg[q,:,None];ownold=np.broadcast_to(s.prior,(60,6)).copy();ownold[:,q]=old[:,q]
  self.scores=dict(**tables,archive_cross=at['cross'],archive_self=at['self'],old_cross=old,old_self=ownold)
  d,od=int(v.argmax()),s.direct;self.qs={k:(d if k=='direct3' else od if k=='old_direct3' else q) for k in ROLES}
  self.noms={k:val.argmax(1) for k,val in self.scores.items()};self.noms['old_cross']=s.cond[q].copy()
  for k,a in [('direct3',d),('old_direct3',od)]:self.noms[k]=np.full(60,a,int)
 def nominations(self,byq):
  return {k:int(self.noms[k][sym(byq[q])]) for k,q in self.qs.items()}

