"""Read-only inference for the actually learned V397B controller. No simulator, reference rollout, hidden terminal, replay training or optimizer is used by these methods.
Inputs: the prior task adapter's public early vector, known goal, original allowed request, legal requests; when the time arrives, the actual two public observations and previous delivery receipt.
"""
from pathlib import Path
import json
import numpy as np,torch
from questions397b2 import Later,Model
from second397v2 import early_score,pbest
class FeedbackPolicy:
 def __init__(self,source_directory,history):
  d=Path(source_directory);pk=torch.load(d/'actual_late_policy_before_early_practice.pt',map_location='cpu',weights_only=False)[history]
  obj=object.__new__(Later)
  for n in ('mu','sd','ou','os','pr'):setattr(obj,n,pk[n])
  obj.mod=Model(len(pk['mu'])+16);obj.mod.load_state_dict(pk['net']);obj.mod.eval();self.later=obj
  w=json.loads((d/'earned_from_complete_programs.json').read_text(encoding='utf8'))[history];self.earned=np.array(w['earned']);self.empirical=np.array(w['glob'])
 def request(self,history,original,goal,legal,mode='achieved'):
  """Batch early requests, *before* a later observation exists. respond/precommit keep the original request."""
  b,goal=np.asarray(original,int),np.asarray(goal,int);x=np.asarray(history,'f');pre=[self.later.predict(x,b,np.full(len(b),v),goal) for v in range(4)]
  if mode in ('respond','precommit'):early=b.copy()
  elif mode=='achieved':early=early_score(self.earned,dict(legal=legal),b,pre,'earned')[0]
  elif mode=='empirical':early=early_score(self.empirical,dict(legal=legal),b,pre,'global')[0]
  elif mode=='unverified_max':early=early_score(None,dict(legal=legal),b,pre,'naive')[0]
  else:raise ValueError(mode)
  return early,np.array([pbest(pre[e]['value'][j]) for j,e in enumerate(early)],int)
 def respond(self,history,original,issued,goal,public_receipts):
  """Return (requested literal or None if already terminal, program code). Code 5 means accept the current visible default; otherwise 0..3 is a literal request."""
  obs=[dict(o4=o4,o5=o5,did=did,nat=o5[9] if o5 is not None else -3,resp=-1) for o4,o5,did in public_receipts]
  q=self.later.predict(np.asarray(history,'f'),np.asarray(original,int),np.asarray(issued,int),np.asarray(goal,int),obs)
  cmd=np.array([pbest(v) for v in q['value']],int);return [None if o['o5'] is None else o['nat'] if a==5 else int(a) for a,o in zip(cmd,obs)],cmd

