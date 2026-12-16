"""Load the same V407 historical predictor, with the retained old curvature for incorporating a lesson."""
from portable407 import Model as Original
from pathlib import Path
import numpy as np
from learner407 import courses
class Model(Original):
 def __init__(self,folder,source,track):
  super().__init__(folder,source,track)
  self.information_inverse=np.load(Path(folder)/f'{source}_{track}_inverse.npy',allow_pickle=False)
 def issue_lesson(self,roots,permutations,mode='learned_precision'):
  """Choices are testable mechanisms, not truth; teacher is still the frozen V407 teacher."""
  ix={int(h):z for z,h in enumerate(self.history)};ids=[ix[int(h)] for h in roots];C=self.X[ids];D=self.Y[ids]
  _,ff,_=courses(self.warm,C,D,permutations);scores=ff@self.teacher;choice=int(np.argmax(scores))
  if mode=='learned_precision':
   l,r=np.asarray(permutations[choice]).reshape(8,2).T
   def contrast(Q):return np.vstack(((Q[l]+Q[r])*.5,(Q[l]-Q[r])*np.sqrt(.75)))
   C,D=contrast(C),contrast(D)
  elif mode!='precision':raise ValueError(mode)
  P=self.information_inverse
  return self.warm+P@C.T@np.linalg.solve(np.eye(len(C))+C@P@C.T,D-C@self.warm),choice,scores

