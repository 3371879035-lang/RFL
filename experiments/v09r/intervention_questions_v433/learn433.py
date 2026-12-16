from pathlib import Path
import json,hashlib,time
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
 with p.open('x',encoding='utf8') as f:json.dump(d,f,allow_nan=False,ensure_ascii=False)
def read(p):return json.loads(p.read_bytes())
def loadgroup(groups):
 data=[];bound=read(HERE/'data'/'bound.json')
 for w in bound['workers']:
  if w['group'] not in groups:continue
  f=HERE/'data'/f"{w['group']}{w['i']}.npz";assert sha(f)==w['sha']
  with np.load(f) as z:data.append({k:z[k] for k in z.files})
 allz={k:np.concatenate([d[k] for d in data]) for k in data[0]};_,idx=np.unique(allz['ids'],return_index=True);return {k:v[idx] for k,v in allz.items()}
def divide(r):
 return int.from_bytes(hashlib.blake2s(str(int(r)).encode(),digest_size=4).digest(),'little')%5
def feat(e,g,q,base6,end6,base7,end7):
 oh=np.eye(4,dtype='f4');return np.concatenate((e,np.stack((np.asarray(g)-1,q),axis=-1),.5*(oh[base6]+oh[base7]),.5*(oh[end6]+oh[end7])),axis=-1).astype('f4')
GRID=np.stack((np.repeat(np.arange(-2,3),5),np.tile(np.arange(-2,3),5)),axis=-1)
def code(a,b):return 5*(a.astype(int)+2)+b+2
FLIP=np.array([2,1,0,3],dtype=np.int64)
class Sampler:
 def __init__(self,d,idx,seed):
  self.root=d['ids'][idx];self.e=d['E'][idx];self.g=d['goal'][idx];self.v=d['V'][idx,...,0];self.m=d['M'][idx];self.raw=d['Z'][idx];self.av=(self.v==0).sum(1)>=2;self.ok=np.flatnonzero(self.av.any(1));self.rng=np.random.default_rng(seed)
 def sample(self,n):
  R=self.rng;i=R.choice(self.ok,n);b=np.arange(n);q=R.integers(2,size=n);q=np.where(self.av[i,q],q,1-q)
  v=self.v[i];a=v[b,:,q];o=R.random((n,24))+2*(a!=0);idx=np.argpartition(o,1,axis=1)[:,:2];t1,t2=idx.T;rem=R.random((n,24));rem[b[:,None],idx]=2;ix=rem.argsort(axis=1)[:,:9];t=ix[:,0];f=ix[:,1:]
  Y=code(v[b[:,None],f,q[:,None]],v[b[:,None],f,1-q[:,None]]);h=(1-np.sign((GRID[Y,0]-GRID[Y,1]).sum(1))).astype(int)
  z=code(v[b,t,q],v[b,t,1-q]);j=R.integers(24,size=n);m=self.m[i,t,j];m=np.where(q==1,FLIP[m],m).astype(int)
  x=feat(self.e[i],self.g[i],q,self.raw[i,t1,0],self.raw[i,t1,1+q],self.raw[i,t2,0],self.raw[i,t2,1+q])
  return x,z,j,m,h,Y
def soft(a):
 a=a.astype('f8');e=np.exp(a-a.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)
class Deploy:
 def __init__(self,p):
  with np.load(p) as f:self.d={k:f[k] for k in f.files}
  d=self.d;self.T=soft(d['t']);self.D=soft(d['h']);self.L=soft(d['m']);self.av=1/(1+np.exp(-d['obs'].astype(float)));self.val=self.T@GRID
 def mix(self,x):
  d=self.d;x=(x-d['mean'])/d['sd'];return soft(np.maximum(0,np.maximum(0,x@d['w0']+d['b0'])@d['w1']+d['b1'])@d['w2']+d['b2'])
 def plan(self,x,rj):
  p=self.mix(x);w=p[:,None]*self.T;weighted=w[:,:,None,None]*self.L;mass=weighted.sum(0);wv=np.einsum('kzjm,ka->zjma',weighted,self.val,optimize=True);val0=w.T@self.val;rem=np.maximum(0,wv.max(3)).sum(2)-np.maximum(0,val0.max(1))[:,None]
  info=(self.av*rem).sum(0);best=int(np.argmax(info));p0=w.sum(0);pr=w.T@self.D/p0[:,None];v0=val0/p0[:,None]
  views={}
  for name,j in [('choice',best),('random',int(rj))]:
   zv=weighted[:,:,j,:];mu=wv[:,j]/mass[:,j,:,None];hh=np.einsum('kzm,kh->zmh',zv,self.D)/mass[:,j,:,None];mu=np.concatenate((mu,v0[:,None,:]),1);hh=np.concatenate((hh,pr[:,None,:]),1)
   # Observable forecast for each future outcome hypothesis before paying for the paired test.
   ll=np.concatenate((self.L[:,:,j,:]*self.av[None,:,j,None],np.broadcast_to(1-self.av[None,:,j,None],(*w.shape,1))),-1)
   event_h=np.einsum('kz,kh,kzm->hm',w,self.D,ll)/(p@self.D)[:,None];views[name]=dict(j=j,gain=float(info[j]),forecast=event_h.tolist(),h=hh.tolist(),v=mu.tolist(),actions=np.argmax(np.concatenate((np.zeros((*mu.shape[:2],1)),mu),2),2).tolist())
  return dict(p_h=(p@self.D).tolist(),p_z=p0.tolist(),h0=pr.tolist(),v0=v0.tolist(),actions0=np.argmax(np.c_[np.zeros(25),v0],1).tolist(),views=views)
