"""Portable NumPy inference. Receipts are evidence for choosing a trial, not a substitute for performing it."""
import numpy as np
DU=np.array([u for u in range(-2,3) for _ in range(3)]+[0]);UG=np.arange(-2,3)
def softmax(x):
 y=np.exp(x-x.max(-1,keepdims=True));return y/y.sum(-1,keepdims=True)
def pairchoice(p,V):
 # p[A,o]; V[A,B,o]. Compare the expectation of the better of each pair, never the maximum of measured futures.
 m=len(p);hi,lo=np.triu_indices(m,1);S=(np.maximum(V[:,hi,:],V[:,lo,:])*p[:,None,:]).sum(-1)
 a,pair=map(int,np.unravel_index(np.argmax(S),S.shape));j=int(hi[pair]);k=int(lo[pair]);means=(V[a,[j,k]]*p[a]).sum(-1)
 if means[1]>means[0]:j,k=k,j
 gap=V[a,k]-V[a,j];use=np.where(gap>0,k,j);adv=float(p[a]@np.maximum(gap,0))
 return dict(a=a,pre=j,other=k,route=use.astype(int),mass=p[a].copy(),gap=gap.copy(),value=float(S[a,pair]),information=adv)
class InquiryNet:
 def __init__(self,f):
  with np.load(f,allow_pickle=False) as d:self.w={k:d[k] for k in d.files}
 def values(self,ctx,x,q,qo):
  w=self.w;m=len(x);ix=np.arange(m);lin=lambda s,t:t@w[s+'w']+w[s+'b'];x0=(x-w['xm'])/w['xs'];H=np.r_[(ctx-w['cm'])/w['cs'],x0[q],np.eye(16,dtype=np.float32)[qo]]
  h=np.tanh(lin('hid',np.tanh(lin('enc',np.column_stack((np.broadcast_to(H,(m,len(H))),x0,ix==q)).astype(np.float32)))));p=softmax(lin('receipt',h))
  aa=np.broadcast_to(h[:,None,:],(m,m,h.shape[1]));bb=aa.transpose(1,0,2);has=x[:,-4]>0
  e=lambda i,j:(x[:,None,i:i+26]==x[None,:,j:j+26]).all(-1)
  ex=np.stack((ix[:,None]==ix[None,:],np.broadcast_to(ix[None,:]==q,(m,m)),np.broadcast_to(ix[:,None]==q,(m,m)),e(0,0),e(0,26)&has[None,:],e(26,0)&has[:,None],e(26,26)&has[:,None]&has[None,:]),-1)
  pair=np.tanh(lin('pair',np.concatenate((aa,bb,aa*bb,ex),-1)));out=lin('pred',np.tanh(pair[:,:,None,:]+w['emb'][None,None,:,:]));probs=softmax(out[:,:,:,:5]);credits=2*np.tanh(out[:,:,:,5:])
  ai=ix[:,None,None,None];bi=ix[None,:,None,None];uq=DU[qo];ts=DU[None,None,:,None]+(ai==q)*uq;tb=UG[None,None,None,:]+(bi==q)*uq;ns=1+(ai==q);nb=1+(bi==q);pick=(tb>0)&(tb*ns>ts*nb)
  ma=((ai==bi)&(ts+UG>0))|((ai!=bi)&~pick&(ts>0));mb=(ai!=bi)&pick
  return p,(probs*ma).sum(-1)*credits[:,:,:,0]+(probs*mb).sum(-1)*credits[:,:,:,1]
 def propose(self,ctx,x,q,qo):return pairchoice(*self.values(ctx,x,q,qo))

