"""A response actor has no environment object, counterfactual outcome, root ID, or unchosen observation."""
import numpy as np
from program391 import prefeatures,livefeatures
class Actor:
 def __init__(self,program,first):
  self.p=program;self.first=first
 def begin(self,obs,sub,exe,ab,g,case,belief):
  ab=np.asarray(ab);X=prefeatures([obs],[sub],[exe],np.array([g]),ab[:1],ab[1:],np.array([case]),np.asarray(belief).reshape(1,2,3))[0]
  slot=int(self.p.start(X[:1])[0][0]) if self.first is None else self.first
  fixed=int(self.p.respond(X[slot:slot+1],None,None,None)[0][0]) if self.p is not None and self.p.mode=='open' else None
  return (int(ab[slot]),fixed),(X[slot:slot+1],obs[-1],fixed)
 def after(self,pending,received,submitted,executed):
  x,old,fixed=pending
  if self.p is None:return -1
  if fixed is not None:return fixed
  z=livefeatures(old,received,submitted,executed)[None]
  return int(self.p.respond(x,z,np.ones(1,bool),np.array([received[-1]]))[0][0])
