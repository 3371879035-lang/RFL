"""Matched proposals. All fit, held-out prediction characteristics fixed before grading."""
from plant533 import *
def compare():
 from onpolicy533 import collect
 from post533 import actual
 from switch533 import typed
 seal('trial.lock',['post.finish','post.lock','post.npz','typed_post.npz','roots.json','select533.py','checkChoice.py'])
 plans=collect('trial')
 grades=jobs(actual,plans)
 dump('trial.grade',grades)
 with np.load('post.npz') as w:
  active=dict(w)
 with np.load('typed_post.npz') as f:
  ext=dict(f)
 data={}
 for arm in list('rsd')+[a+b for a in 'rsd' for b in ('_none','_all')]:
  changes=[]
  for h,(q,y,_) in zip(plans,grades,strict=True):
   if arm not in h['arms']:continue
   u=h['arms'][arm];v=u['j'];x=u['features']
   assert q==u['q']
   s=np.mean(active[arm]@np.r_[1.,x])
   t=np.mean(ext[arm]@np.r_[1.,typed(x)])
   inc=int(sum(y[:,v]==3)-sum(y[:,0]==3))
   changes.append((s>0,t>0,u['raw_gain']>0,inc))
  rawnet=sum(c[-1] for c in changes if c[2])
  winner='raw';best=rawnet
  for j,kind in enumerate(('calibrated','typed')):
   rej=[c[-1] for c in changes if not c[j]]
   net=sum(c[-1] for c in changes if c[j])
   if rej and sum(rej)<=0 and (net>best or (net==best and winner=='raw')):
    winner=kind;best=net
  data[arm]=winner
  if winner=='typed':active[arm]=ext[arm]
  if winner=='raw':
   active[arm].fill(0)
   active[arm][:,1:3]=[1.,-1.]
 Path('active').mkdir()
 put('active/method.json',data)
 np.savez('active/post.npz',**active)
 seal('trial.finish',['trial.open','trial.grade','active/method.json','active/post.npz'])
 print('training-only held-out selection',data,flush=True)
