"""Drop-in factual-test reader; receives only what was publicly observed in the two tests."""
import numpy as np
from receipt402_r2 import design,contrast,getpost
from hypothesis402 import whole
MODES=('original_scalar','calibrated_scalar','real_facts','matched_capacity_placebo')
class ReceiptTrial:
 def __init__(self,inquiry,weights):
  self.ins=inquiry;self.B=inquiry.B;self.q=inquiry.select('practical').q;self.pair=self.B.pairs[self.q];self.ws=weights
 def read(self,dy,left,right):
  B=self.B;a,b=self.pair;y=np.zeros(7);y[a]=dy
  m,f=design(B.m,B.C,B.R,B.c,[[a,b]],y);self.fact=contrast(left,right);self.pred=dict(zip(MODES,[x[0] for x in getpost(m,f,self.fact[None,:],self.ws)]));_,_,self.C=B.first(self.q,dy);self.nom={n:int(B.ii[np.argmax(v[B.ii])]) for n,v in self.pred.items()};return self.nom
 def keep(self,method,actual_nominee_minus_original):
  p=self.nom[method];m=self.pred[method];d=np.eye(7)[p]-np.eye(7)[0];v,_=whole(m,self.C,self.B.R,d,actual_nominee_minus_original);return int(p if v[p]>v[0] else 0)

