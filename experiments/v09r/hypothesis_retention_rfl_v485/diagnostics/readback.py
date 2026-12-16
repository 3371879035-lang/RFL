"""Post-lock descriptive analysis; no simulator, no new training, no regrading."""
from collections import Counter
import json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parents[1]
def read(f):return json.loads((p/(f+'.json')).read_bytes())
for f,h in read('RESULTS')['hashes'].items():assert hashlib.sha256((p/f).read_bytes()).hexdigest()==h
def mechanism():
 witness=[];out=Counter()
 for x,y in zip(read('mechanism'),read('mg')):
  if x['entry']['y'][2] or not x['donor']:continue
  e=x['event'];evt=bool(e and x['first_div'][0]>=0 and not x['truth']['y'][2] and x['truth']['at']<0 and x['truth']['n']>e[0]+8)
  for mode in ('free','verified'):
   for j,tab in enumerate(y['data']):
    t={tuple(k):v for k,v in tab};o=t[tuple(x['b'])];a=t[tuple(x['trial'])]
    q=tuple(x['branch']['full'][mode]['q']);f=t[q]
    for name in ('full','summary','wrong','sealed','repeat'):
     b=t[tuple(x['branch'][name][mode]['q'])]
     out[mode+'_'+name+'_lost']+=int(o['y'][2] and not b['y'][2])
     out[mode+'_'+name+'_fullonly']+=int(not o['y'][2] and f['y'][2] and not b['y'][2])
     out[mode+'_'+name+'_otheronly']+=int(not o['y'][2] and b['y'][2] and not f['y'][2])
    if q[9]<0:continue
    b=t[q[:4]+q[7:]+((-1,-1,-1) if len(q)==10 else ())]
    if evt and not o['y'][2] and o['at']>=0 and a['vs0']>=0 and a['at']<0 and a['n']>o['at']+8 and not a['y'][2] and not b['y'][2] and f['y'][2] and min(f['vsA'],f['vsB'],b['vs0'])>=0:
     witness.append([mode,x['r'],701+j,o['at'],o['n'],a['n'],b['n'],f['n'],b['vs0'],f['vsA'],f['vsB']])
 return dict(data=out,strict=witness)
def flows():
 n=Counter();dif=[];cf=read('sg');trials=Counter()
 for row,g in zip(read('streams'),cf):
  x=json.loads(row);a,b=x['arms'][:2]
  def fail(u):return sum(l['y']!=None and not l['y'][2] for l in u['log'])
  delta=sum(map(fail,a))-sum(map(fail,b))
  dif.append([delta,x['r'],max(map(fail,a)),max(map(fail,b))])
  for j,u in enumerate(a):
   for l in u['log']:
    z=l.get('diagnostic')
    if not z:continue
    if z['status']=='danger_persists':
     h='early' if z['first']<z['at'] else 'late' if z['first']>z['at'] else 'same'
     n[h]+=1
     if l['k']=='probe':n['probe_'+h]+=1
    if l.get('resumed'):n['resumed_'+z['status']]+=1
  for z in g['cf']:
   for label in ('all','combo' if z['combo'] else 'single'):
    trials[label+'_changed_trace']+=z['trace'][1]!=z['trace'][2]
    trials[label+'_won']+=z['ask']<z['masked']
    trials[label+'_lost']+=z['ask']>z['masked']
 return dict(timing=n,read=trials,worst=sorted(dif)[-5:],best=sorted(dif)[:5])
def memory():
 out=[]
 for row in read('memory'):
  x=json.loads(row)
  for j,(a,_) in enumerate(x['br']):
   if a['joint']>=.95:out.append([x['r'],j,a['joint'],a['held'],a['frozen'],a['increment']])
 return out
print(json.dumps(dict(mechanism=mechanism(),flow=flows(),posterior=memory()),indent=2))