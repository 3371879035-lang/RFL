from common440 import *
from policy439 import K
def shared(lib,prep,r,paid):
 return np.r_[prep[0],np.clip((r-lib.sc['mr'])/lib.sc['sr'],-7,7),paid/B].astype('f4')
def options(p):
 # All features exist before buying the next observation. Integrate the frozen model's possible observations, not the actual new trajectory.
 mass=p.mass;J=(p.L*p.w[None,:,None]).transpose(0,2,1)@p.rf.reshape(len(p.w),27);J=J.reshape(NQ,-1,3,9)
 for v in range(3):
  j=WHOLE+v;n=K+int(p.y0 is not None and p.v0-1==v)
  J[j,:9,v]=(n*J[j,:9,v]+mass[j,:9,None]*np.eye(9))/(n+1)
 q=np.arange(NQ)[:,None];k=np.arange(mass.shape[1])[None,:];nv=p.nom
 pj=J[q,k,nv];keep=p.keep[q,k,nv];rn=(pj*keep).sum(-1)
 nc=(mass[...,None]*np.eye(3)[nv]).sum(1);dist=(rn[...,None]*np.eye(3)[nv]).sum(1);dist=np.c_[1-dist.sum(1),dist]
 g=(p.net[q,k,nv]*keep).sum((1,2));focus=p.nom[0,0];base=(p.w@((p.rf[:,focus])@E3));joint=(p.L*p.w[None,:,None]).transpose(0,2,1)@(p.rf[:,focus]@E3)
 j=WHOLE+focus;n=K+int(p.v0-1==focus);joint[j,:9]=(n*joint[j,:9]+mass[j,:9,None]*E3)/(n+1)
 tv=(abs(joint[:,:,2]/max(base[2],1e-15)-joint[:,:,0]/max(base[0],1e-15)).sum(1))*.5
 return np.c_[np.eye(NQ)[1:],p.cost[1:]/B,(p.score[1:]-p.score[0]),(g[1:]-g[0]),np.broadcast_to([g[0],p.score[0]],(NQ-1,2)),nc[1:],dist[1:],np.broadcast_to(dist[0],(NQ-1,4)),tv[1:],np.broadcast_to(base,(NQ-1,3)),np.sum(mass[1:]**2,1),mass[1:].max(1)].astype('f4')

class Pairs:
 def __init__(self,z,c):
  self.z=z=np.asarray(z,int);self.c=np.asarray(c,int);self.s,self.t=np.where(~np.eye(len(z),dtype=bool));self.n=len(z)
  self.g=np.c_[np.zeros(len(z)),U[z[:,-3:]]];d=self.g[:,:,None]-self.g[:,None,:];self.plus=np.maximum(d,0);self.psum=self.plus.sum(0);self.gsum=self.g.sum(0)
 def labels(self,p):
  z,c,s,t,n=self.z,self.c,self.s,self.t,self.n;jj=np.arange(1,NQ)[:,None]
  ob=z[s].T;v=p.nom[jj,ob];y=z[t[None,:],LOCAL+v];a=np.where(p.keep[jj,ob,v,y],v+1,0)
  v0=p.nom[0,0];u=z[t,LOCAL+v0];a0=np.where(p.keep[0,0,v0,u],v0+1,0);C=p.paid+c[s].T+c[t[None,:],LOCAL+v];C0=p.paid+c[t,LOCAL+v0];w=1-C/B;w0=1-C0/B
  plus=(self.psum[a,a0]-self.plus[s,a,a0]-self.plus[t,a,a0])/(n-2)
  minus=(self.psum[a0,a]-self.plus[s,a0,a]-self.plus[t,a0,a])/(n-2)
  g0=(self.gsum[a0]-self.g[s,a0]-self.g[t,a0])/(n-2)
  pos=(w*plus).mean(1);neg=(w*minus).mean(1);delay=((w-w0)*g0).mean(1);du=(plus-minus).mean(1)
  return np.stack([(a!=a0).mean(1),pos,neg,delay,(C-C0).mean(1)/B,du,pos-neg+delay],axis=1)

