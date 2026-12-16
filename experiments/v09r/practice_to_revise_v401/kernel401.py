"""Do not count a nominal request as a second distinct plan, or 60 correlated contrasts as 60 independent families."""
import numpy as np
class FamilyKernel:
 def __init__(self,legal=True,unit=True):
  self.count=np.ones((5,5))+2*np.eye(5);self.legal=legal;self.unit=unit;self.seen=set()
 def observe(self,root,nominal,v0,v1):
  if root in self.seen:raise ValueError('family already contributed to this law')
  self.seen.add(root);ops=[a for a in range(6) if not self.legal or a!=nominal];mass=2*len(ops)*(len(ops)-1);z=np.zeros((5,5))
  for ia,a in enumerate(ops):
   for b in ops[:ia]:
    x,y=v0[a]-v0[b],v1[a]-v1[b]
    for sign in (-1,1):z[sign*x+2,sign*y+2]+=1;z[sign*y+2,sign*x+2]+=1
  assert int(z.sum())==mass;self.count+=z/(mass if self.unit else 1.)
 def conditional(self):return self.count/self.count.sum(1,keepdims=True)
