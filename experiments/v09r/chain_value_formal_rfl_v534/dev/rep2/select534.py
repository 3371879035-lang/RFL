"""Matched proposals. All fit, held-out prediction characteristics fixed before grading."""
from plant534 import *
def compare():
 from onpolicy534 import collect
 from post534 import actual
 from switch534 import typed
 seal('trial.lock',['post.finish','post.lock','post.npz','typed_post.npz','roots.json','select534.py','checkChoice.py'])
 plans=collect('trial')
 grades=jobs(actual,plans)
 dump('trial.grade',grades)
 active=dict(np.load('post.npz'));data={};modes={};totals={}
 for prefix in ('plain_',''):
  w=dict(np.load(prefix+'post.npz'));ext=dict(np.load(prefix+'typed_post.npz'))
  for arm in list('rsd')+[a+b for a in 'rsd' for b in ('_none','_all')]:
   changes=[]
   for h,(q,y,_) in zip(plans,grades,strict=True):
    if arm not in h['arms']:continue
    u=h['arms'][arm];assert q==u['q']
    if prefix:u=u['plain']
    v=u['j'];x=u['features']
    score=np.mean(w[arm]@np.r_[1.,x])
    t=np.mean(ext[arm]@np.r_[1.,typed(x)])
    inc=int(sum(y[:,v]==3)-sum(y[:,0]==3))
    changes.append((score>0,t>0,u['raw_gain']>0,inc))
   winner='raw';best=sum(c[-1] for c in changes if c[2])
   for j,kind in enumerate(('calibrated','typed')):
    rej=[c[-1] for c in changes if not c[j]]
    net=sum(c[-1] for c in changes if c[j])
    if rej and sum(rej)<=0 and (net>best or (net==best and winner=='raw')):
     winner=kind;best=net
   if arm not in data or best>totals[arm]:
    data[arm]=winner;totals[arm]=best;modes[arm]='plain' if prefix else 'rank'
    active[arm]=ext[arm] if winner=='typed' else w[arm].copy()
    if winner=='raw':
     active[arm].fill(0);active[arm][:,1:3]=[1.,-1.]
 Path('active').mkdir()
 put('active/nom.json',modes);print(modes)
 put('active/method.json',data)
 np.savez('active/post.npz',**active)
 seal('trial.finish',['active/nom.json','trial.open','trial.grade','active/method.json','active/post.npz'])
 print('training-only held-out selection',data,flush=True)
