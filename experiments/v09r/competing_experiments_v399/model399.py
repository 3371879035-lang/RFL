"""Train a retrieval metric and evidence channels on physically measured, jointly observed response profiles.
Neither an optimal-action label nor a hidden simulator variable is an input to fitting or querying."""
from prepare399 import P,j,write
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from collections import Counter
def utility(b,z,g):return np.where((b&~z)!=0,-1,((z&~b&g)!=0).astype(int))
def marginal(dup,d):return np.stack([np.bincount(dup[:,a]+2,weights=d,minlength=5) for a in range(4)])
def pick(val,n):
 best=int(np.argmax(val));return n if val[n]>=val[best]-1e-12 else best
def evcode(z,did,nxt,n):return (z^z[:,n,None])+4*(did==np.arange(4))+8*(nxt!=nxt[:,n,None])
def bc(x,num):return np.bincount(x,minlength=num)
def chan(r):
 vs=np.arange(16);fn=lambda a,b,dy,rr:(1-rr)*(a[:,None]==b[None,:])+rr/dy
 return fn(vs%4,vs%4,4,r[2])*fn((vs//4)%2,(vs//4)%2,2,r[3])*fn(vs//8,vs//8,2,r[4])
class Embed(nn.Module):
 def __init__(self,d):
  super().__init__();self.net=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,24));self.scale=nn.Parameter(torch.tensor(5.));self.noise=nn.Parameter(torch.tensor([-1.3,-1.4,-1.35,-1.4,-.9]))
 def forward(self,x):return F.normalize(self.net(x),dim=-1)
 def rho(self):return .002+.996*self.noise.sigmoid()
class Bank:
 def __init__(self,i,k,C):
  a=dict(np.load(P/'warm'/f'{i}{k}.npz'));self.rng=np.random.default_rng(C['seed']+i*719+(k=='T')*47);self.C=C;self.rows=[];self.singles={};self.ids=set();self.sigs=set();self.x0=a['x'].mean(0);self.sd=a['x'].std(0)+.25
  for e in zip(*[a[n] for n in ('rt','x','nat','B','z','did','nxt')]):self.add(*e)
  torch.manual_seed(C['seed']+i*311+int(k=='T'));self.net=Embed(len(self.x0));self.opt=torch.optim.AdamW(self.net.parameters(),lr=.002);self.fit(C['warm'])
 def add(self,rt,x,n,b,z,did,nxt):
  rt=int(rt);p=(int(b),*map(int,z),*map(int,did),*map(int,nxt));new=p not in self.sigs
  if rt not in self.ids:
   self.rows.append((rt,np.asarray(x,'f'),int(n),int(b),np.asarray(z,int),np.asarray(did,int),np.asarray(nxt,int)));self.ids.add(rt);self.sigs.add(p);self.singles.pop(rt,None)
  return new
 def single(self,rt,x,n,c):
  if rt not in self.ids:self.singles[int(rt)]=(x,n,c)
 def fit(self,updates):
  rr=self.rows;rt,X,n,B,z,did,nxt=map(np.asarray,zip(*rr));self.rt,self.B,self.z=rt,B,z;self.ev=np.stack([evcode(z,did,nxt,k) for k in range(4)]);self.xn=(X-self.x0)/self.sd;inp=torch.as_tensor(self.xn,dtype=torch.float32);N=len(rr);log=[];Si=list(self.singles.values())
  if Si:sx,sn,sc=map(np.asarray,zip(*Si));six=torch.as_tensor((sx-self.x0)/self.sd,dtype=torch.float32)
  for _ in range(updates):
   I=self.rng.integers(N,size=self.C['batch']);J=self.rng.choice(N,min(N,self.C['support']),replace=False);nq=n[I];q=(nq+self.rng.integers(1,4,len(I)))%4;t=(nq+1+((q-nq)%4-1+self.rng.integers(1,3,len(I)))%3)%4;assert np.all(t!=q)&np.all(t!=nq)
   e=self.net(inp[J]);sc0=self.net(inp[I])@e.T*(1+F.softplus(self.net.scale));sc0=sc0.masked_fill(torch.as_tensor(I[:,None]==J),-1e5);rho=self.net.rho()
   def lk(s,y,K,i):return torch.log((1-rho[i])*torch.as_tensor((s==y[:,None]).astype('f'))+rho[i]/K)
   bb=B[I];cc=z[I,nq];histB=np.broadcast_to(B[J],(len(I),len(J)));histC=z[J[None],nq[:,None]];lB=lk(histB,bb,4,0);lC=lk(histC,cc,4,1)
   def codelike(a):
    h=self.ev[nq[:,None],J[None],a[:,None]];v=self.ev[nq,I,a];return lk(h%4,v%4,4,2)+lk(h//4%2,v//4%2,2,3)+lk(h//8,v//8,2,4)
   mode=self.rng.integers(3,size=len(I));lw=sc0+(lB+lC)*torch.as_tensor(mode>0)[:,None]+codelike(q)*torch.as_tensor(mode==2)[:,None];lt=codelike(t);f=-torch.logsumexp(torch.log_softmax(lw,1)+lt,1).mean()
   # The regular stream teaches frequency of actual default outcomes; no guesses inserted for its untried actions.
   if Si:
    ix=self.rng.integers(len(Si),size=min(len(I),len(Si)));ss=self.net(six[ix])@e.T*(1+F.softplus(self.net.scale));cs=z[J[None],sn[ix,None]];f=f-.33*torch.logsumexp(torch.log_softmax(ss,1)+lk(cs,sc[ix],4,1),1).mean()
   else:f=f-.33*torch.logsumexp(torch.log_softmax(sc0,1)+lC,1).mean()
   self.opt.zero_grad();f.backward();self.opt.step();log.append(float(f.detach()))
  with torch.no_grad():self.embedding=self.net(inp).numpy();self.rho=self.net.rho().numpy().copy();self.inv=float(1+F.softplus(self.net.scale));self.channel=chan(self.rho)
  return dict(complete=N,ordinary_partial=len(Si),updates=updates,loss=float(np.mean(log)),noise=self.rho)
 def weight(self,x):
  with torch.no_grad():e=self.net(torch.as_tensor((x-self.x0)/self.sd,dtype=torch.float32).reshape(1,-1)).numpy()[0]
  v=(self.embedding@e)*self.inv;w=np.exp((v-v.max()).astype(float));return w/w.sum()
 def baseL(self,n,b,c):
  r=self.rho;return ((1-float(r[0]))*(self.B==b)+r[0]/4)*((1-float(r[1]))*(self.z[:,n]==c)+r[1]/4)
 def obsL(self,n,q,v,terminal=False):
  e=self.ev[n,:,q];return (1-float(self.rho[2]))*((e%4)==v%4)+self.rho[2]/4 if terminal else self.channel[e,v]
 def delta(self,n,g,known=None):
  if known is None:
   b=self.B[:,None];v=self.z;d=self.z[:,n,None]
  else:
   b,c=known;d=np.asarray(c);v=(self.z^self.z[:,n,None])^c
  return utility(b,v,g)-utility(b,d,g)
 def capture(self):
  return dict(rows=self.rows,singles=self.singles,net=self.net.state_dict(),opt=self.opt.state_dict(),mu=self.x0,sd=self.sd,rng=self.rng.bit_generator.state,active_rows=len(self.rt))
def norm(x):return x/x.sum()
def design(B,w,n,g,b,c,coin,routine):
 d=B.delta(n,g,(b,c));codes=B.ev[n];arms=[a for a in range(4) if a!=n];cards=[]
 for r in arms:
  y=d[:,r];prior=w@y;fy=np.bincount(y+2,weights=w,minlength=5);sig=(B.B*4+B.z[:,n])*16+codes[:,r];m=np.bincount(sig,weights=w,minlength=256);ys=np.zeros(256,int);ys[sig]=y;pos=np.flatnonzero((ys>0)&(m>0));neg=np.flatnonzero((ys<=0)&(m>0));rivals=[int(pos[m[pos].argmax()]),int(neg[m[neg].argmax()])] if pos.size and neg.size else []
  for q in arms:
   if q==r:continue
   joint=np.bincount(codes[:,q]*5+y+2,weights=w,minlength=80).reshape(16,5);joint=B.channel.T@joint;p=joint.sum(1);after=(joint@np.arange(-2,3))/p;v=float(np.maximum(0,joint@np.arange(-2,3)).sum()-max(prior,0));refine=float(np.sum((joint/p[:,None]-fy)**2*p[:,None]));explain=[]
   for id0 in rivals:
    take=np.where(sig==id0)[0];pr=np.bincount(codes[take,q],weights=w[take]/m[id0],minlength=16)
    explain.append(dict(id=id0,root=int(B.rt[take[np.argmax(w[take])]]),mass=float(m[id0]),repair_gain=int(ys[id0]),p=pr,delta_terminal_mask=id0%4,delivered=int(id0//4%2),next_diff=int(id0//8%2)))
   sep=0. if not rivals else float(abs(explain[0]['p']-explain[1]['p']).sum()/2)
   cards.append(dict(r=r,q=q,voi=v,information=refine,contrast=sep,rivals=explain,prior=float(prior),target_probability=fy,probe_obs_probability=p,if_answer_repair_mean=after))
 rank=lambda t:(round(t['voi'],11),t['information']);pickr=arms[int(coin[0]*3)%3] if routine else max(cards,key=rank)['r'];menu=[v for v in cards if v['r']==pickr];wanted=max(menu,key=rank);rand=menu[int(coin[1]*2)%2];dis=max(menu,key=lambda v:(v['contrast'],v['information']));return pickr,wanted['q'],rand['q'],dis['q'],menu
class Ridge:
 def __init__(self,kind):self.kind=kind;self.rows=[];self.theta=None
 def value(self,x):
  if self.theta is None:return .5 if self.kind=='link' else 0.
  m,s,coef=self.theta;return float(((x-m)/s)@coef)
 def learn(self,x,w,z):self.rows.append((x,float(w),float(z)))
 def fit(self):
  if not self.rows:return
  X,w,z=map(np.asarray,zip(*self.rows));m=X.mean(0);s=X.std(0)+.17;m[0]=0;s[0]=1;x=(X-m)/s;R=np.eye(x.shape[1])*2;R[0,0]=.4;p=np.zeros(x.shape[1]);p[0]=.5 if self.kind=='link' else 0.;self.theta=m,s,np.linalg.solve(x.T@(x*w[:,None])+R,x.T@z+R@p)
def smooth_feature(B,xs,xt,D,P,Q,sw):
 return np.r_[1.,np.mean(abs(xs-xt)/(B.sd)),np.sqrt(np.mean(((xs-xt)/B.sd)**2)),np.linalg.norm(Q-P),np.mean(P**2),np.mean(Q**2),D,1/np.sum(sw**2)/len(sw)]
def winner(p,n):
 val=p@np.arange(-2.,3.);alts=[v for v in range(4) if v!=n];best=max(alts,key=lambda a:val[a]);raw=best if val[best]>0 else n;fs=np.r_[1,val[best],val[best]-max(val[v] for v in alts if v!=best),p[best],p[best,3:].sum(),p[best,:2].sum(),np.eye(4)[best],np.eye(4)[n]];return best,raw,fs,val

