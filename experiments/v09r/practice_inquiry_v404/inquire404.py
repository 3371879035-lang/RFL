"""A deployable two-question state transition. Does not know environmental tapes or untried answers."""
from adaptive404 import receipt
import numpy as np
class CrossExam:
 def __init__(self,policy,rows,sg,mode='active'):
  self.pol=policy;self.rows=rows;self.X=np.array([r['xf'] for r in rows]);self.sg=sg;self.mode=mode;self.rich=mode not in ('solo_scalar','yoked_scalar');self.H=[]
 def prior(self):return self.pol.read(self.X,[],self.rich)
 def first(self,actual,draw=0,other=0,yoked=None):
  self.H=[(0,receipt(actual,self.sg))];mode=self.mode
  if yoked is None:self.i=self.pol.ask(self.X,self.H,mode if mode not in ('candidate','no_final') else 'active',draw,other)
  else:self.i=int(yoked)
  return self.i,self.pol.read(self.X,self.H,self.rich)
 def second(self,actual):
  self.H.append((self.i,receipt(actual,self.sg)));self.k,self.p,self.mu,dist=self.pol.decide(self.X,self.H,self.rich);return self.k,self.p,self.mu,dist
 def whole(self,actual):
  y=actual['Y'];d=y[1]-y[0];return self.pol.keep(self.mu,d,self.p,self.rich,self.mode!='no_final')
