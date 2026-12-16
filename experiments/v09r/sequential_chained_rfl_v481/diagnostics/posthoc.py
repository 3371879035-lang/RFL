"""Descriptive cuts on committed ledgers only. No second draw or policy import."""
from pathlib import Path
import json,hashlib
from collections import Counter,defaultdict
import numpy as np
base=Path(__file__).resolve().parents[1]
def read(x):return json.loads((base/(x+'.json')).read_bytes())
r=read('RESULTS')
assert all(hashlib.sha256((base/x).read_bytes()).hexdigest()==h for x,h in r['hashes'].items())
old=base.parent/'contrastive_chained_rfl_v480';hashes=json.loads((old/'RESULTS.json').read_bytes())['hashes']
assert all(hashlib.sha256((old/x).read_bytes()).hexdigest()==h for x,h in hashes.items())
print('prior files',len(hashes))
m=read('memory');grades=read('tg')
for a in (0,1):
 wins=fails=0
 for x,y in zip(m,grades):
  for j in range(2,7):
   b=x['br'][j][a];g=y['br'][j]
   fails+=sum(l['y'] and not l['y'][2] or 0 for l in b['log'])
   i=g['qs'].index(b['opts'][b['held']]);wins+=sum(t[i][2] for t in g['panels'][2])
 print('stable_series',a,fails,wins)
blocks=[(x['r'],a) for x in m for a,_ in x['br'] if a['frozen']]
print('n-strata',Counter(len(a['strata']) for _,a in blocks))
print('strata by roots',len({r for r,a in blocks if a['strata']}),len({r for r,a in blocks if len(a['strata'])>=2}))
print('max post',max((a['joint'],r,a['strata']) for r,a in blocks))
print('number of current pairs',Counter(sum(sum(v) for v in a['pairs'].values()) for _,a in blocks))
del m,grades,blocks
views=['full','wrong']
cs=Counter()
for x,y in zip(read('mechanism'),read('mg')):
 if not x['donor'] or x['entry']['y'][2]:continue
 arms=[x['branch'][k]['free']['q'] for k in views]
 cs['different']+=arms[0]!=arms[1]
 for v in y['data']:
  p={tuple(q):u for q,u in v}
  if p[tuple(x['b'])]['y'][2]:continue
  a,b=[p[tuple(q)]['y'][2] for q in arms];cs['both']+=a*b;cs['full_only']+=a*(1-b);cs['wrong_only']+=b*(1-a)
print(cs)
for x,y in zip(read('challenge'),read('cg')):
 for i,b in enumerate(y['rows']):
  for w in b['wins']:
   if x['choice']==w[0]:print('selected',x['r'],i+701,y['mode'],w)
a=defaultdict(list)
for g in read('sg'):
 for u in g['cf']:
  val=u['now']-u['ask'];e=u['value'][0]
  for key in [(g['pressure'][u['e']],int(u['combo'])),('left',int(u['left']//512)),('quarter',u['e']//2),('failurePositive',int(e>0))]:
   a[key].append([1,val,e])
for k,v in a.items():print(k,np.round(np.sum(v,axis=0),3))
# Optimistic envelope: same confirmed contexts, same counts, replace each usable observation by favorable extremes.
def envelope(strata,tau):
 gen=np.random.default_rng(481);prec=1/tau**2;rhs=0
 for ix,(ep,mu,(n,x,l,y),cells) in enumerate(strata):
  if cells:
   z=gen.dirichlet(np.array([0,sum(cells),0,0])+.5,8192);v=z[:,1]-z[:,2]
  else:v=gen.beta(l+.5,.5,8192)-gen.beta(.5,n+.5,8192)
  if ix==len(strata)-1:
   w=np.exp(-.5*(v-mu-rhs/prec)**2/(tau**2+1/prec))
   return w[v>.05].sum()/w.sum()
  wt=1/(tau*tau+v.var());prec+=wt;rhs+=(v.mean()-mu)*wt
hyp=[(envelope(b['strata'],b['frozen'][3]),x['r']) for x in read('memory') for b,_ in x['br'] if b['strata']]
print('all-favorable replay',len(hyp),max(hyp),len({r for v,r in hyp if v>=.95}))
