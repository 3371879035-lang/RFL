"""Outcome-conditioned practical values of allocating one real trial, not labels for causes."""
import torch
from torch import nn
from torch.nn import functional as F
DU_LIST=[u for u in range(-2,3) for _ in range(3)]+[0]
def keep_masks(q,uq,a,ua,bs,ub):
 # Return two disjoint events: empirical rule would retain A vs distinct B; remainder is the old operation.
 eq=(a==bs);ts=ua+(a==q)*uq;ns=1+(a==q).long();tb=ub+(bs==q)*uq;nb=1+(bs==q).long();choose=(tb>0)&(tb*ns>ts*nb)
 return (eq&(ts+ub>0))|(~eq&~choose&(ts>0)),~eq&choose
class Ranker(nn.Module):
 def __init__(self,cw,xw):
  super().__init__()
  self.enc=nn.Linear(cw+2*xw+17,64);self.hid=nn.Linear(64,40);self.receipt=nn.Linear(40,16)
  self.pair=nn.Linear(3*40+7,48);self.emb=nn.Embedding(16,48);self.pred=nn.Linear(48,7)
  nn.init.normal_(self.emb.weight,std=.2)
  self.register_buffer('DU',torch.tensor(DU_LIST));self.register_buffer('UG',torch.arange(-2,3))
 def programs(self,c,x,q,qo):
  n,m,_=x.shape;ar=torch.arange(n);ix=torch.arange(m)[None,:];v=torch.cat((c,x[ar,q],F.one_hot(qo,16).float()),1)
  return self.hid(self.enc(torch.cat((v[:,None].expand(-1,m,-1),x,(ix==q[:,None])[:,:,None].float()),-1)).tanh()).tanh()
 def conditional(self,h,x,q,a,o,uq):
  n,m,_=h.shape;ar=torch.arange(n);ii=torch.arange(m)[None,:];xa=x[ar,a];ha=h[ar,a];a2=xa[:,-4]>0;b2=x[:,:,-4]>0
  e=lambda i,j:(x[:,:,j:j+26]==xa[:,None,i:i+26]).all(-1)
  extra=torch.stack((ii==a[:,None],ii==q[:,None],(a==q)[:,None].expand(-1,m),e(0,0),e(0,26)&b2,e(26,0)&a2[:,None],e(26,26)&a2[:,None]&b2),-1).float()
  pair=self.pair(torch.cat((ha[:,None].expand_as(h),h,ha[:,None]*h,extra),-1)).tanh()
  raw=self.pred((pair+self.emb(o)[:,None]).tanh());probs=raw[:,:,:5].softmax(-1);credits=2*raw[:,:,5:].tanh()
  ua=self.DU[o];bs=ii[:,:,None]
  ma,mb=keep_masks(q[:,None,None],uq[:,None,None],a[:,None,None],ua[:,None,None],bs,self.UG[None,None,:])
  val=(probs*ma).sum(-1)*credits[:,:,0]+(probs*mb).sum(-1)*credits[:,:,1]
  return raw,credits,val
 def losses(self,d):
  c,x,rawx,q,qo,a,o,ub,mu,valid,wt=d
  h=self.programs(c,x,q,qo);ar=torch.arange(len(c));ln=self.receipt(h[ar,a]);uq=self.DU[qo];z,credits,pred=self.conditional(h,rawx,q,a,o,uq)
  aa,bb=keep_masks(q[:,None],uq[:,None],a[:,None],self.DU[o][:,None],torch.arange(x.shape[1])[None,:],ub)
  ya=mu[ar,a][:,None];truth=aa*ya+bb*mu;err=pred-truth
  def avg(x):return (x*valid).sum(1)/valid.sum(1)
  nll=F.cross_entropy(ln,o,reduction='none')
  nxt=avg(-z[:,:,:5].log_softmax(-1).gather(-1,(ub+2)[:,:,None]).squeeze(2))
  cr=avg(aa*(credits[:,:,0]-ya).square()+bb*(credits[:,:,1]-mu).square())
  mse=avg(err.square());pair=2*avg((err-avg(err)[:,None]).square())
  ls=torch.stack((nll,nxt,cr,mse,pair),1)
  vals=(ls*wt[:,None]).mean(0);return vals@vals.new_tensor([.25,.25,1.,1.,1.]),vals

