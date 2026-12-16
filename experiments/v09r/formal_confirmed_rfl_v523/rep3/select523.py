"""Matched proposals. All fit, held-out prediction characteristics fixed before grading."""
from plant523 import *
def compare():
 from onpolicy523 import collect
 from post523 import actual
 seal('trial.lock',['post.finish','post.lock','post.npz','roots.json','select523.py','checkChoice.py'])
 plans=collect('trial')
 grades=jobs(actual,plans)
 dump('trial.grade',grades)
 with np.load('post.npz') as w:
  active=dict(w)
 data={}
 for arm in 'rsd':
  changes=[]
  for h,(q,y,_) in zip(plans,grades,strict=True):
   if h['arm']!=arm:continue
   u=h['arms'][arm];v=u['j']
   assert q==u['q']
   d=np.mean(active[arm]@np.r_[1.,u['features']])
   inc=int(sum(y[:,v]==3)-sum(y[:,0]==3))
   changes.append((d>0,u['raw_gain']>0,inc))
  rejected=sum(v for c,b,v in changes if not c)
  gain=sum(v*(int(c)-int(b)) for c,b,v in changes)
  keep=any(not c for c,b,v in changes) and rejected<=0 and gain>=0
  data[arm]='calibrated' if keep else 'raw'
  if not keep:
   active[arm].fill(0)
   active[arm][:,1:3]=[1.,-1.]
 Path('active').mkdir()
 put('active/method.json',data)
 np.savez('active/post.npz',**active)
 seal('trial.finish',['trial.open','trial.grade','active/method.json','active/post.npz'])
 print('training-only held-out selection',data,flush=True)
