"""Portable V398B learned question and late policy, with resumable factual memory.
Deployment calls consume the public feature vector at the actual t5 receipt; neither task terminal nor reference is an input.
"""
from pathlib import Path
import json,numpy as np
class FeedbackProgram:
 def __init__(self,path):
  self.p=Path(path);self.A=json.loads((self.p/'programs.json').read_bytes());self.mem=dict(np.load(self.p/'memory.npz'));self.Q=dict(np.load(self.p/'question.npz'))
  self.code={int(g):{o['id']:o['rule'] for o in opts} for g,opts in self.A['tested'].items()}
 def ask(self,features,available,draw,explore):
  if not available:return None
  # draw and explore are assigned before this witness: the exploration budget stays explicit.
  idx=list(available);random=idx[min(len(idx)-1,int(float(draw)*len(idx)))];s=self.Q
  if not s['y'].size:return random
  sc=(np.array(features)-s['mu'])/s['sd']@s['w']+s['average'];return random if explore<.25 or not np.ptp(sc[idx])>0 else max(idx,key=lambda a:sc[a])
 def late(self,b,g,receipt_features,prior_reaction,prior_neural,method='selected'):
  group=int(b)*4+int(g);id0=self.A['chosen'].get(str(group),{}).get(method,'natural')
  if id0 in ('natural','old_r','neural'):return {'natural':4,'old_r':int(prior_reaction),'neural':int(prior_neural)}[id0]
  r=self.code[group][id0];x=np.asarray(receipt_features);v=float(x@r['vec']) if r['kind']=='projection' else x[r['cut']];right=r['kind']=='flat' or (v-r['edge'])*r['dir']>=0
  return int(r['hi'] if right else r['lo'])
 def resume(self):
  # Called only to resume investigation/training. Fixed-policy inference above needs numpy only.
  from program398 import Memory,Question
  m=Memory();s=self.mem;q=Question()
  for rt,b,g,x,y in zip(s['roots'],s['b'],s['g'],s['x'],s['y']):m.add(int(rt),int(b),int(g),x,y)
  for group,rows in self.A['tested'].items():m.candidates[int(group)].extend(rows)
  for x,y in zip(self.Q['x'],self.Q['y']):q.add(x,y)
  m.prepare();q.fit();return m,q

