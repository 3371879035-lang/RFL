from memory437 import F,mem,dig,HOME,wr,rd,np,SEED,EDGEQ,SW,PR,WAIT,Q,EFFECT,Path,M
import os,time,sys
import torch
from torch import nn
import torch.nn.functional as TF
torch.set_num_threads(2);torch.set_num_interop_threads(1)
TIMES=(60.,300.,900.,1800.);BATCH=36
class Net(nn.Module):
 def __init__(self,dim):
  super().__init__();self.g=nn.Sequential(nn.Linear(dim,80),nn.SiLU(),nn.Linear(80,32));self.t=nn.Parameter(torch.tensor(5.5))
 def forward(self,query,bank):
  a=TF.normalize(self.g(query),dim=-1);b=TF.normalize(self.g(bank),dim=-1);return ((1+TF.softplus(self.t))*(a[:,None,:]*b).sum(-1)).softmax(-1)
 def export(self,f):
  n=lambda t:t.detach().cpu().numpy();np.savez_compressed(f,W=n(self.g[0].weight).T,b=n(self.g[0].bias),W2=n(self.g[2].weight).T,b2=n(self.g[2].bias),temp=n(1+TF.softplus(self.t)))
class Data:
 def __init__(self):
  self.X=mem('xx');self.tr=mem('train');self.D=mem('dev');self.don=self.X[self.tr];self.near=mem('neighbors');self.A,self.T,self.B=(mem(k) for k in ('initp','waitp','B'));self.m,self.sig,self.br=(mem('all_'+k) for k in ('m','wait','branch'));self.target=np.eye(9,dtype='f4')[self.br[:,:,2:]].sum(1)
 def batch(self,ix,rng):
  B=len(ix);i=np.arange(B);d=rng.integers(4,size=B);t0=rng.integers(32,size=B);t1=(t0+1+rng.integers(31,size=B))%32;m=self.m[ix,t0,d];kind=rng.integers(3,size=B);q=rng.integers(WAIT,size=B)
  sw=np.where(d==1,28,np.where(d==3,27,27+rng.integers(2,size=B)))
  q=np.where(kind==1,sw,q);q=np.where((kind==2)|((kind==0)&(m%5==0)),29+rng.integers(3,size=B),q);nr=self.near[ix];a=self.A[nr,d[:,None],m[:,None]]
  wait=q<WAIT;jj=np.flatnonzero(wait);kk=np.flatnonzero(~wait);lik=np.empty_like(a)
  if len(jj):
   obs=self.sig[ix[jj],t0[jj],d[jj],q[jj]];lik[jj]=self.T[nr[jj],d[jj,None],m[jj,None],q[jj,None],obs[:,None]]
  if len(kk):
   nq=q[kk]-SW;obs=self.br[ix[kk],t1[kk],nq];lik[kk]=self.B[nr[kk],nq[:,None],obs[:,None]]
  y=(self.target[ix]-np.eye(9,dtype='f4')[self.br[ix,t0,2:]]-np.eye(9,dtype='f4')[self.br[ix,t1,2:]])/30
  arr=(self.X[ix],self.don[nr],a,lik,self.B[nr][:,:,-3:,:],y)
  return [torch.from_numpy(np.array(v,dtype='f4',copy=True)) for v in arr]
def objective(model,b):
 x,p,a,lik,C,y=b;w=model(x,p);norm=lambda z:z/z.sum(1,keepdims=True).clamp_min(1e-20);log=lambda z:z.clamp_min(1e-14).log()
 m=(w*a).sum(1);w1=norm(w*a);z=(w1*lik).sum(1);w2=norm(w1*lik);scalar=0
 for pp,factor in ((w,.25),(w2,.75)):
  dist=(pp[:,:,None,None]*C).sum(1);scalar-=factor*(y*log(dist)).sum(-1).mean()
  for j in (0,1,2):
   psg=dist[:,:,EFFECT==j].sum(-1);ysg=y[:,:,EFFECT==j].sum(-1);scalar-=.35*factor*(ysg*log(psg)).mean()
 return scalar-.20*log(m).mean()-.30*log(z).mean()
def fit(rep):
 start=time.time();d=Data();seed=(437663,437671)[rep];torch.manual_seed(seed);rng=np.random.default_rng(seed);nr=np.random.default_rng(437948);val=[d.batch(nr.choice(d.D,BATCH),nr) for i in range(22)];net=Net(d.X.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.002)
 def dev():
  with torch.no_grad():return float(np.mean([objective(net,b).item() for b in val]))
 init=dev();rows=[];active=0.;steps=0;wr(F/f'begin_{rep}.json',dict(utc=start,initial=init,params=sum(t.numel() for t in net.parameters()),seconds=list(TIMES),seed=seed))
 for until in TIMES:
  while active<until:
   ts=time.monotonic()
   for _ in range(10):
    b=d.batch(rng.choice(d.tr,BATCH),rng);loss=objective(net,b);opt.zero_grad(set_to_none=True);loss.backward();opt.step();steps+=1
   active+=time.monotonic()-ts
  f=F/f'net_{rep}_{int(until)}.npz';net.export(f);dv=dev();row=dict(rep=rep,target=until,active=active,steps=steps,dev=dv,sha=dig(f),file=f.name);wr(F/f'mark_{rep}_{int(until)}.json',row);rows.append(row);print(rep,until,steps,dv,flush=True)
 wr(F/f'learner_{rep}.json',dict(complete=True,initial=init,params=sum(t.numel() for t in net.parameters()),rows=rows,selected=min(rows,key=lambda r:r['dev']),utc=time.time(),wall=time.time()-start))
if __name__=='__main__':fit(int(sys.argv[1]))

