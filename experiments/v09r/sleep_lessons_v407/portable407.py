"""Inference for V407. Requires NumPy and learner407.py, not the simulator/trainer.
The caller must supply the REAL first failing trajectory, query results and confirmation."""
from pathlib import Path
import numpy as np
from learner407 import courses,model,design,question,after
class Model:
 def __init__(self,folder,source,track):
  with np.load(Path(folder)/f'{source}_{track}.npz',allow_pickle=False) as f:
   self.warm=f['warm'];self.history=f['history'];self.X=f['X'];self.Y=f['Y'];self.teacher=f['teacher']
 def issue_lesson(self,roots,permutations):
  """Lock these 16 actual historical tasks and candidate pairings BEFORE a new task."""
  ix={int(h):z for z,h in enumerate(self.history)};p=[ix[int(h)] for h in roots]
  students,phi,rule=courses(self.warm,self.X[p],self.Y[p],permutations)
  scores=phi@self.teacher;chosen=int(np.argmax(scores))
  return students[chosen+2],chosen,scores
 def choose_trial(self,W,ordinary_path,goal,options_with_exam):
  """4 editable options + a distinct fifth, never probed or nominated."""
  X=design(ordinary_path,goal,options_with_exam);p,mu=model(W,X);q=question(p)
  return q,(p,mu,q)
 @staticmethod
 def after_trial(pending,observed):
  """observed=(public event category, factual utility difference, factual goal difference)."""
  return after(*pending,observed)
 @staticmethod
 def after_confirmation(actual_utility_difference):
  return actual_utility_difference>0

