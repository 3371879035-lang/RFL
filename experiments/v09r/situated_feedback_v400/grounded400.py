"""Correct the execution-time algebra. Works with the NumPy deployment model; no training or simulator dependency."""
import numpy as np
class GroundedDecision:
 def __init__(self,base,version='identity'):self.base,self.version=base,version
 def early(self,*a,**kw):return self.base.early(*a,**kw)
 def option(self,y):return self.base.option(y)
 def late(self,z):
  y=self.base.late(z).copy()
  if not z[-2]:return y
  nominal=int(np.argmax(z[96+9:96+13]));top=int(np.argmax(y[:4]-y[4]))
  if self.version=='skip' and top==nominal:y[:4]=y[4]
  elif self.version=='identity':y[nominal]=y[4]
  return y

