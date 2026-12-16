"""Projected public history and generative, calibrated likelihoods for *future natural* action effects."""
from world447 import ROOT,rd,wr,enc,dig,np,hashlib
import torch
from torch import nn
torch.set_num_threads(1)
K=6;YV=np.arange(-2,3,dtype=float);NZ=K*5
def ten(x,typ=torch.float32):return torch.as_tensor(x,dtype=typ)
def codes(a,m,s,C):
 x=(np.asarray(a)-m)/s;ds=(x*x).sum(-1,keepdims=True)-2*x@C.T+(C*C).sum(-1);return np.argmin(ds,axis=-1)
class Forecast(nn.Module):
 def __init__(self,n):
  super().__init__();self.h=nn.Sequential(nn.Linear(n,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU());self.pr=nn.Linear(48,5);self.design=nn.Embedding(5,12);self.mem=nn.Embedding(NZ+1,12);self.cue=nn.Embedding(5,18);self.body=nn.Sequential(nn.Linear(72,48),nn.SiLU());self.joint=nn.Sequential(nn.Linear(66,32),nn.SiLU());self.pk=nn.Linear(32,K);self.end=nn.Linear(32,K*5);self.price=nn.Linear(48,1)
 def obs(self,h,d,last):
  b=self.body(torch.cat((h,self.design(d),self.mem(last)),dim=1));m=len(b);v=self.joint(torch.cat((b[:,None,:].expand(-1,5,-1),self.cue.weight[None].expand(m,-1,-1)),dim=2));k=self.pk(v).log_softmax(-1);s=self.end(v).reshape(m,5,K,5).log_softmax(-1);return (k[...,None]+s).flatten(2),torch.sigmoid(self.price(b).squeeze(-1))
def calibrate(rows,py,t):
 # row is a positive law of the observation given one possible future natural consequence. Preserve probability normalization, not independent double votes.
 mix=np.einsum('...y,...yz->...z',py,rows);z=t*np.log(rows.clip(1e-14))+(1-t)*np.log(mix.clip(1e-14))[...,None,:];z-=z.max(-1,keepdims=True);z=np.exp(z);return z/z.sum(-1,keepdims=True)
def bysign(r,prior):
 z=np.stack([np.sum(r[...,:2,:]*prior[...,:2,None],axis=-2)/prior[...,:2].sum(-1)[...,None],r[...,2,:],np.sum(r[...,3:,:]*prior[...,3:,None],axis=-2)/prior[...,3:].sum(-1)[...,None]],axis=-2);return z
def unpack_joint(pq,prs,a2,t):
 z=calibrate(a2,prs,t);jj=pq.transpose(0,2,1)[...,None]*z;post=jj/jj.sum(-2,keepdims=True);mu=np.einsum('dqys,y->dqs',post,YV);return z,jj,post,mu
class Predictor:
 def __init__(self,name):
  self.o=ROOT/name;self.lock=rd(self.o/'lock.json');assert dig(self.o/'model.pt')==self.lock['sha'] and dig(self.o/'processing.npz')==self.lock['processing']
  with np.load(self.o/'processing.npz') as f:self.proc=dict(f)
  self.net=Forecast(len(self.proc['mx']));self.net.load_state_dict(torch.load(self.o/'model.pt',map_location='cpu',weights_only=True));self.net.eval();self.t=self.lock['temperature']
 def symbol(self,u,y):return int(5*codes(u,self.proc['mp'],self.proc['sp'],self.proc['C'])+y+2)
 @torch.inference_mode()
 def propose(self,X,kept):
  p=self.proc;net=self.net;x=ten(((X-p['mx'])/p['sx'])[None]);h=net.h(x);prior=net.pr(h).softmax(-1)[0].numpy().astype(float);d=torch.arange(5);n=NZ;a1,c1=net.obs(h.expand(5,-1),d,torch.full((5,),n));d2=d.repeat_interleave(n);a2,c2=net.obs(h.expand(n*5,-1),d2,torch.arange(n).repeat(5))
  q1=calibrate(a1.exp().numpy().astype(float),np.broadcast_to(prior,(5,5)),self.t);j1=prior[None,:,None]*q1;marg=j1.sum(1);p1=(j1/marg[:,None,:]);mu1=np.einsum('dyz,y->dz',p1,YV);r2,j2,p2,mu2=unpack_joint(j1,p1.transpose(0,2,1),a2.exp().numpy().astype(float).reshape(5,n,5,n),self.t)
  py=prior@YV;ev=np.maximum(np.einsum('dqys,y->dqs',j2,YV),0).sum((1,2));pn=c1.numpy().astype(float);pc=c2.numpy().astype(float).reshape(5,n);fee=128*(pn+(marg*pc).sum(1));gain=(1-fee/128)*(ev-int(kept)*py);single=(1-pn[0])*(np.maximum(j1[0].T@YV,0).sum()-int(kept)*py)
  information=(j2.sum(2)*(mu2-py)**2).sum((1,2));best=int(np.lexsort((np.arange(5),-information,-gain))[0]);return dict(prior=prior,chosen=best,extra=bool(gain[best]>single),gains=gain,single=float(single),fee=fee,uncond=py,info=information,q1=q1,p1=p1,r2=r2,p2=p2,mu1=mu1,mu2=mu2,marg=marg)
 def sign(self,P):
  return dict(chosen=P['chosen'],extra=P['extra'],prior=P['prior'],gains=P['gains'],single=P['single'],fee=P['fee'],typical_signed=P['uncond'],info=P['info'],under_hypotheses=bysign(P['q1'],np.broadcast_to(P['prior'],(5,5))),map_sha=hashlib.sha256(np.round(P['mu2'],10).astype('<f8').tobytes()).hexdigest())
 def read_first(self,plan,d,u,y):
  z=self.symbol(u,y);p=plan['p1'][d,:,z];return dict(j=z,mu=float(plan['mu1'][d,z]),forecasts=bysign(plan['r2'][d,z],p),map=plan['mu2'][d,z],p=p)
