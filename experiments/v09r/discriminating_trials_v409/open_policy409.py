"""Exact simulator-free OpenInquiry class used in open409.py; public inference only."""
import numpy as np
from inquiry409 import features
from learner407 import design
from history409 import symbol
class OpenInquiry:
 def __init__(self,bank,tr,g,slate):
  self.s=s=bank.from_public(tr,g,slate[:6]);idx={int(v):i for i,v in enumerate(bank.ids)};ii=np.array([idx[int(v)] for v in s.ids])
  x=design(tr,g,slate);p0,_,zz=features(x,bank.w,bank.glob);ds=((zz[None,:,None,:]-bank.embedding[ii,None,:,:])**2).sum(-1);aa=ds.argmin(2);near=np.take_along_axis(ds,aa[:,:,None],axis=2)[:,:,0]
  alpha=.75*np.exp(-near*.5)[:,:,None];self.p=alpha*bank.p[ii[:,None],aa]+(1-alpha)*p0;assert np.allclose(self.p[:,:6],s.p,rtol=1e-11,atol=1e-12);self.p[:,:6]=s.p
  self.m=np.einsum('r,rqo->qo',s.w,self.p);self.joint=np.einsum('r,rqo,ra->qoa',s.w,self.p,s.v,optimize=True);self.cond=self.joint.argmax(2);self.val=self.joint.max(2).sum(1);self.info=np.einsum('r,rqo->q',s.w,self.p*np.log(self.p/self.m))
  self.val[:6]=s.qval;self.info[:6]=s.info;self.cond[:6]=s.cond
 def ask(self,rand):
  q=int(self.val.argmax());return dict(open_value=q,six_value=int(self.val[:6].argmax()),open_info=int(self.info.argmax()),six_info=int(self.info[:6].argmax()),open_uniform=int(rand),direct3=self.s.direct,mask_open=q,self_open=q)
 def read(self,role,q,receipt):
  o=symbol(receipt)
  if role in ('direct3','mask_open'):return self.s.direct
  if role=='self_open':
   v=self.s.prior.copy()
   if q<6:v[q]=self.joint[q,o,q]/self.m[q,o]
   return int(v.argmax())
  return int(self.cond[q,o])
