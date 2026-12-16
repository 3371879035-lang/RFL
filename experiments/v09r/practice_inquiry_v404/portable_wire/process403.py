"""Public, NumPy-only: issue falsifiable local forecasts, revise a case belief, nominate, confirm."""
import numpy as np
from program402 import pid,canon,sta
from receipt402_r2 import design
from hypothesis402 import whole
SENSORS=np.array([1,3,4,5,6]);TIMES=range(5,14);M=45;V=np.eye(7)
LABELS=('unreached','lower','equal','higher')
def events(left,right):
 z=np.zeros((9,5),np.uint8);l=left['tr'];r=right['tr'];n=min(len(l),len(r))-5
 if n>0:z[:n]=(np.sign(np.asarray([v[0] for v in l[5:5+n]])[:,SENSORS]-np.asarray([v[0] for v in r[5:5+n]])[:,SENSORS])+2).astype('B')
 return z.reshape(-1)
def signatures(menu):
 return np.array([[p[0],p[1] if isinstance(p[1],int) else 2] for p in menu],'int8')
def feature(ep,actual,ins):
 tr=actual['tr'];sub=actual['sub'];did=[v[2] for v in tr];f=[]
 for j in range(7):
  z=ep.enact(j);one=np.zeros(6,'f')
  for t in range(5,len(tr)):
   op=int(z.next(t,tr[t][0]+[tr[t][1]],sub[:t],did[:t],tr[4][0]))
   if op!=tr[t][1]:one[op]=1;one[4]=(t-4)/9;one[5]=len(tr)/14;break
  f.extend(one)
 return np.r_[ins.B.x,f].astype('f')
def enc(X,W):return np.tanh(np.tanh(X@W[0].T+W[1])@W[2].T+W[3])
class Store:
 def __init__(self,X,H,U,G,roots,W,K):
  self.X,self.H,self.U,self.G,self.roots,self.W,self.K=X,H,U,G,roots,W,K
  if len(X):
   self.Z=enc(X,W);self.sd=self.Z.std(0)+.07
 def lookup(self,x,g):
  if not len(self.X):return Local(None,None,None,None,None,g)
  d=np.mean(((self.Z-enc(x,self.W))/self.sd)**2,1);kk=min(len(d),self.K);ix=np.argpartition(d,kk-1)[:kk];ix=ix[np.lexsort((ix,d[ix]))];v=d[ix]-d[ix[0]];w=np.exp(-v/(np.median(v)+.02));w/=w.sum()
  return Local(self.H[ix],self.U[ix],self.G[ix],self.roots[ix],w.astype(float),g)
class Local:
 def __init__(self,H,U,G,roots,weight,g):
  self.H,self.U,self.G,self.roots,self.w0,self.g=H,U,G,roots,weight,g;self.empty=H is None
  if self.empty:return
  self.tar=(U[:,5,:].astype(float)+U[:,6,:])/2
  one=np.eye(4,dtype='f');self.targ=(one[H[:,5]]+one[H[:,6]])*.5;self.cat=[]
  for tapes in ((0,3),(1,4)):self.cat.append((one[H[:,tapes[0]]]+one[H[:,tapes[1]]])*.5)
 def future(self,w):
  if self.empty:return np.full((7,M,4),.25)
  return .98*np.einsum('i,ijkl->jkl',w,self.targ)+.005
 def terminal(self,w):
  return np.zeros(7) if self.empty else w@self.tar
 def scores(self,w,step,valid):
  if self.empty:return np.zeros((7,M)),np.zeros((7,M)),self.future(w),np.ones((7,M),int)
  pred=self.future(w);sg=np.where(pred[:,:,1]>pred[:,:,3],1,3);target=np.take_along_axis(self.targ,np.broadcast_to(sg[None,:,:,None],(*self.targ.shape[:3],1)),axis=3)[:,:,:,0];F=self.cat[step]
  p=np.einsum('i,ijkl->jkl',w,F);base=np.einsum('i,ijk->jk',w,target);ut=w@self.tar
  pc=np.einsum('i,ijkl,ijk->jkl',w,F,target)-p*base[:,:,None];uc=np.einsum('i,ijkl,ij->jkl',w,F,self.tar)-p*ut[:,None,None]
  Gp=np.sum(pc**2/(p+.02),2);Gu=np.sum(uc**2/(p+.02),2);return Gp,Gu,pred,sg
 def update(self,w,j,c,d,y,step):
  if self.empty:return w
  tapes=((0,3),(1,4),(2,))[step];freq=np.mean(np.stack([(self.U[:,t,j]==d) if y is None else (self.U[:,t,j]==d)&(self.H[:,t,j,c]==y) for t in tapes]),0);k=len(tapes);back=(w@freq+.05/(5 if y is None else 20))/1.05;like=k*freq+2*back;return w*like/(w@like)
 def other(self,j,c,d,step):
  if self.empty:return None,None
  # No actor gets donor root number as a feature; return provenance to the recorder only.
  ix=np.flatnonzero(np.all(self.G[:,[0,j],:]==self.g[[0,j],:][None],axis=(1,2)))
  for i in ix:
   for t in ((0,3),(1,4))[step]:
    if self.U[i,t,j]==d:return int(self.H[i,t,j,c]),[int(self.roots[i]),int(t)]
  return None,None
class Path:
 def __init__(self,local,B,calib,beta):
  self.local,self.B,self.calib,self.beta=local,B,calib,float(beta);self.wp=self.ws=local.w0;self.mean=B.m.copy();self.C=B.C.copy();self.step=0
 def forecast(self,j,c):return self.local.future(self.wp)[j,c]
 def issue(self,mode='verified',uniform=None):
  ok=self.B.ii;gp,gu,p,s=self.local.scores(self.wp,self.step,ok);merit=gp if mode=='process_only' else np.sqrt(gp*gu)
  if uniform is not None and (mode=='random' or not np.any(merit[ok])):j,c=uniform
  else:
   u=int(np.argmax(merit[ok]));j,c=int(ok[u//M]),int(u%M)
  return int(j),int(c),int(s[j,c]),p[j,c].copy()
 def read(self,j,c,dy,outcome):
  B=self.B;t=self.step;d=V[j]-V[0];m,C=whole(self.mean,self.C,B.R,d,dy)
  if t==0:
   f=np.zeros(7);f[j]=dy;_,xx=design(B.m,B.C,B.R,B.c,[[j,0]],f);v=xx[0]@self.calib;m+=v-v[0]
  self.mean,self.C=m,C
  self.ws=self.local.update(self.ws,j,c,dy,None,t);self.wp=self.local.update(self.wp,j,c,dy,outcome,t);self.step+=1
 def delta(self):return self.local.terminal(self.wp)-self.local.terminal(self.ws)
 def nominate(self):
  v=self.mean+self.beta*self.delta();ids=self.B.ii;return int(ids[np.argmax(v[ids])]),v
 def keep(self,p,dy,read=True):
  _,m=self.nominate();d=V[p]-V[0];v=whole(m,self.C,self.B.R,d,dy)[0] if read else m;return int(p if v[p]>v[0] else 0),float(v[p]-v[0])

