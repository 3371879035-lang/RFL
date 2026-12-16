"""Pure numerical recomputation. No controller/environment imports."""
from pathlib import Path
import json,functools
from collections import Counter
import numpy as np
import horizonaudit491 as ha
D=Path(__file__).resolve().parent
@functools.lru_cache(None)
def pars():return json.loads((D/'selected.json').read_bytes())
@functools.lru_cache(None)
def heads():
 return {k:tuple(np.array(v) for v in w) for k,w in json.loads((D/'values.json').read_bytes()).items()}
def switch_test(s,best):
 if s is None:return
 old,q,x,v,ok=s
 if isinstance(x[2],str):
  value=ha.eval_bid(x[2],x[3:])[0]
 else:
  a,b=pars()['price'];value=a+b*np.dot(x,pars()['coef'])
 assert old!=q and abs(v-value)<1e-7 and ok==(v>0)
 assert best==(q if ok else old)
def proof(ids):
 model=pars();data=json.loads((D/'chosen_examples.json').read_bytes())
 assert [u['r'] for u in data]==ids
 X=[];Y=[];U=[];V=[];P=[];split=[];later=[];steps=0
 for k,z in enumerate(data):
  steps+=z['steps']+sum(a[0] for g in z['grades'] for a in g)
  assert len(z['actions'])==len(z['grades'])==len(set(map(tuple,z['actions'])))
  for role,j,i,q,x in z['examples']:
   assert i!=q and len(z['grades'][i])==len(z['grades'][q])==8
   diff=sum(b[1]-a[1] for a,b in zip(z['grades'][i],z['grades'][q]))/8
   X.append(x);Y.append(diff);split.append(k<480)
  if z['future']:
   feats,labels=z['future'];assert len(labels)==8
   for d,*t in labels:
    assert len(t)==len(feats)
    for f,g in zip(feats,t):
     U.append(f);V.append([d>=0,0<=g<d]);later.append(k>=480)
 x=np.array(X);y=np.array(Y);use=np.array(split)
 w=np.array(model['coef']);g=x[use].T@(x[use]@w-y[use])+4*w
 assert abs(g).max()<1e-5 and model['n']==len(x) and model['won']==sum(x[:,1])
 h=np.stack([np.ones(sum(~use)),x[~use]@w],axis=1)
 b=np.array(model['price']);assert abs(h.T@(h@b-y[~use])+[2*b[0],.5*(b[1]-1)]).max()<1e-5
 u=np.array(U);v=np.array(V,float);test=np.array(later)
 for j,w in enumerate(model['timing']):
  pr=1/(1+np.exp(-(u@w)));eligible=np.ones(len(u),bool) if not j else v[:,0]>0
  keep=eligible&~test
  assert abs(u[keep].T@(pr[keep]-v[keep,j])+32*np.array(w)).max()<1e-5
  val=eligible&test
  P.append(dict(n=int(val.sum()),positives=int(v[val,j].sum()),pred=pr[val].mean(),brier=((v[val,j]-pr[val])**2).mean(),reference=((v[val,j]-v[keep,j].mean())**2).mean()))
 return dict(steps=steps,training=int(use.sum()),cal=int(sum(~use)),after_success=int(sum(x[:,1])),recur_timely=P,price=b.tolist())
def gate_report(groups):
 by={}
 for pair in groups:
  for x in pair:
   if x['entry']['y'][2]:continue
   arms=x['branch']
   for k,arm in arms.items():
    for stage in ('common','free','verified'):
     step=arm[stage];s=step['switch'];switch_test(s,step['i'])
     if not s:continue
     a,b,z,pred,ok=s
     for tag in ('all','success' if z[1] else 'fail','accepted' if ok else 'blocked',('success_' if z[1] else 'fail_')+('accepted' if ok else 'blocked')):
      c=by.setdefault(k+'_'+stage+'_'+tag,Counter());c['num']+=1;c['pred']+=pred if isinstance(z[2],str) else 0;c['n_H']+=int(isinstance(z[2],str));c['pred_esc']+=4*np.subtract(*ha.eval_bid(z[2],z[3:])[1][1:3]) if isinstance(z[2],str) else pred*4;c['accepted']+=int(ok)
      for pan in x['_panels']:
       i,j=(pan[tuple(arm['menu'][idx])]['y'][2] for idx in (a,b))
       c['rescued']+=int(j>i);c['harmed']+=int(j<i);c['opportunity']+=j-i;c['realized']+=int(ok)*(j-i)
 return by