"""Same two whole trials for four policies. No simulator, unseen outcomes or hidden cause."""
from pathlib import Path
import numpy as np
from portable408 import Policy as V408
from leave408 import Gate
class Policy(V408):
 def __init__(self,folder,source,track):
  super().__init__(folder,source,track)
  with np.load(Path(folder)/f'{source}_{track}_leave.npz',allow_pickle=False) as f:self.leave=Gate(f['w'],f['mean'])
 def after_trials(self,session,goal,actual_second):
  """Call instead of session.after_second_whole; returns real policy choices and predicted advantage."""
  m=session.after_second_whole(actual_second);(q,o0),(a,o1),(b,o2)=session.H
  return self.leave.select(goal,session.case.o,q,o0,a,o1,b,o2,session.scores(),m)

