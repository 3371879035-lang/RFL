"""Post hoc ledger cuts only. No simulator, optimizer or policy queries."""
from pathlib import Path
from collections import Counter
import json,hashlib
D=Path(__file__).resolve().parent.parent
def read(x):return json.loads((D/(x+'.json')).read_bytes())
def fails(l):return int(l['y'] is not None and l['y'][2]==0)
def stats(b):
 ans=Counter()
 for l in b['log']:
  d=l.get('decision')
  ans['paid']+=l['k']=='probe'
  ans[l['k']]+=fails(l)
  if not d:continue
  x=d['x'];tag='same' if x[-2] else 'changed' if x[-1] else 'novel'
  if l['k']=='probe':
   ans[tag]+=l['n'];ans[tag+'_buys']+=1
   ans['reprice']+=d['value'][2]
 return ans
r=read('RESULTS')
assert all(hashlib.sha256((D/k).read_bytes()).hexdigest()==h for k,h in r['hashes'].items())
z={'hashes':len(r['hashes'])}
w=[Counter(),Counter()];cat=Counter()
for x in read('memory'):
 for j,soft in enumerate(x['soft'][:5]):
  empty=x['br'][2+j][1];p,q=map(stats,(empty,soft))
  w[0].update(p);w[1].update(q)
  cat[str((p['paid'],q['paid']))]+=1
z['stable']=w;z['pair']=cat
d=[Counter(),Counter()];c=Counter()
for x,g in zip(read('streams'),read('sg')):
 for j,k in enumerate(g['pressure']):
  for i,arm in enumerate(('rfl','strong','scalar','fixed','no_combo','off','nocert','ablate')):
   b=x['arms'][i][j]
   d[k][arm]+=sum(map(fails,b['log']))
 for t in g['cf']:
  a,f,m,p,hold=t['trace'];c['different']+=m!=f
  c['first_cost']+=int(a[0][1]==0)-int(p[0][1]==0)
  c['later']+=sum(k==0 for n,k in a[1:])-sum(k==0 for n,k in p[1:])
z['fail_by_mode']=d;z['cf']=c
v=Counter();z['lost_prior']=[];z['recovery_counts']={}
for a,b in zip(read('challenge'),read('cg')):
 for l in a['recovery']:
  v['pre']+=l['e'][-1];v['reused']+=l['pick']==l['e'][0]
  v['typed']+=int(a['check']['diagnostic']['typ']!=None)
  v['possible']+=l['e'][1]>=0
  v['notseen']+=l['e'][5]<0
 for j,t in enumerate(b['rows']):
  for i,bo,x,y,u,*_ in t['wins']:
   if not bo and min(x,y,u)>=0 and a['all'][i]==a['check']['before']['q']:
    z['lost_prior'].append([a['r'],701+j,a['check']['paid'],a['check']['diagnostic'],a['check']['observed']['summary'],a['check']['after']['q']])
z['recover']=v
extra=Counter()
for x,g in zip(read('mechanism'),read('mg')):
 if x['entry']['y'][2] or 'wrong' not in x['branch']:continue
 arm=x['branch']['full'];slot=arm['check'];pre=slot['before']['q'];after=slot['after']['q']
 delta=0
 for row in g['data']:
  pan={tuple(q):d for q,d in row}
  i,j=[pan[tuple(m)]['y'][2] for m in (pre,after)]
  delta+=j-i
 paid=slot['paid'];failed=not slot['observed']['summary'][2]
 for group in ['all', 'paid' if paid else 'direct',('probe' if paid else 'deploy')+('_fail' if failed else '_win')]:
  extra[group]+=1;extra[group+'_switch']+=pre!=after
  extra[group+'_change']+=delta;extra[group+'_plus']+=delta>0;extra[group+'_minus']+=delta<0
z['full_slot']=extra
purchases=Counter()
for y in read('tg'):
 for l in y['soft_cf']:
  keys=['now','restore','masked','ask','keep']
  for k in keys:purchases[k]+=l[k]
  purchases['N']+=1
  purchases['spent']+=l['trace'][1][0][0]
  purchases['delta']+=l['now']-l['ask']
  purchases['init']+=int(l['trace'][0][0][1]==0)-int(l['trace'][1][0][1]==0)
z['stable_matched']=purchases
print(json.dumps(z,ensure_ascii=False,indent=2))
