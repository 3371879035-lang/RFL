import numpy as np,torch,pickle
from torch import nn
from process403 import Store,sta
from program402 import NX,Ridge,canon
def coeff(net):return tuple(v.detach().numpy().copy() for a in (net.trunk[0],net.trunk[2]) for v in (a.weight,a.bias))
class Encoder(nn.Module):
 def __init__(self):
  super().__init__();self.trunk=nn.Sequential(nn.Linear(NX+42,72),nn.Tanh(),nn.Linear(72,32),nn.Tanh());self.process=nn.Linear(32,7*45*4);self.value=nn.Linear(32,7)
 def forward(self,x):e=self.trunk(x);return self.process(e).reshape(-1,7,45,4),self.value(e)
class Book:
 def __init__(self,seed,c,cal):
  torch.set_num_threads(1);torch.manual_seed(seed);self.r=np.random.default_rng(seed);self.c=c;self.net=Encoder();self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0014);self.cal=cal;self.fit=[2.,0.];self.X=[];self.H=[];self.U=[];self.G=[];self.roots=[];self.cans=[];self.nstep=0;self.hist=[];self.default=[None,'V402'];dim=len(sta(np.zeros(91,'f')));self.heads={n:Ridge(dim,7,6.) for n in ('verified','random_practice','ordinary')};self.block=None;self.rev=0;self.ad=0;self.ordinary_updates=0;self.elect={};self.refresh()
 def refresh(self):
  values=[np.asarray(v) for v in (self.X,self.H,self.U,self.G,self.roots)];self.store=Store(*values,coeff(self.net),self.c['neighbors'])
 def beta(self):return self.fit[1]/self.fit[0]
 def local(self,x,G):return self.store.lookup(x,G)
 def put(self,x,H,U,G,root,can,extra,scalar,held):
  self.X.append(x);self.H.append(H.astype('B'));self.U.append(U.astype('b'));self.G.append(G);self.roots.append(root);self.cans.append(np.asarray(can)==np.arange(7))
  ix=np.flatnonzero(self.cans[-1])[1:];dx=extra[ix]-extra[0];y=(held[ix]-held[0])-(scalar[ix]-scalar[0]);self.fit[0]+=float(dx@dx/len(ix));self.fit[1]+=float(dx@y/len(ix))
 def ordinary(self,x,c,slot,u):
  val=np.where(c==c[slot],u,np.nan)
  for s in self.heads.values():s.add(x,val)
  self.ordinary_updates+=1
 def verified_example(self,mode,x,c,items):
  # One whole case carries one contribution per physically distinct tested program, not per alias or held suffix.
  tgt=np.full(7,np.nan)
  for slot,val in items:tgt[c==c[slot]]=val
  self.heads[mode].add(x,tgt,1/max(1,len(set(c[s] for s,_ in items))))
 def propose(self,mode):
  s=self.heads[mode];s.seal();return s.W.copy()
 def train(self,N):
  if not self.X:return
  H=np.asarray(self.H);U=np.asarray(self.U);X=np.stack(self.X);can=np.stack(self.cans);losses=[]
  for rep in range(N):
   idx=self.r.integers(0,len(H),32);tt=self.r.integers(0,7,len(idx));t=torch.from_numpy(H[idx,tt].astype('int64'));p,y=self.net(torch.from_numpy(X[idx]));ok=torch.from_numpy(can[idx]);ok[:,0]=False;w=ok/ok.sum(1,keepdim=True);lp=nn.functional.cross_entropy(p.permute(0,3,1,2),t,reduction='none').mean(-1);target=torch.from_numpy(U[idx].mean(1).astype('f'));ls=(lp*w).sum(1).mean();ly=(((y-y[:,:1]-target).square())*w).sum(1).mean();loss=ls+ly;self.opt.zero_grad();loss.backward();self.opt.step();self.nstep+=1;losses.append([float(ls.detach()),float(ly.detach())])
  self.hist.append(np.mean(losses,0).tolist());self.refresh()
 def snap(self):
  return dict(store=self.store,cal=self.cal,beta=self.beta(),default=self.default,extra_heads={n:self.propose(n) for n in self.heads},roots=len(self.store.X),steps=self.nstep,fit=self.fit.copy(),adopted=self.ad,reviewed=self.rev,ordinary=self.ordinary_updates)

