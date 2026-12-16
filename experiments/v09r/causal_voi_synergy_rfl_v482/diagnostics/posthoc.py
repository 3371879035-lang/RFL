"""Descriptive decompositions of v482. No learner or simulator."""
from pathlib import Path
import json,hashlib
from collections import Counter,defaultdict
import numpy as np
base=Path(__file__).resolve().parents[1]
def read(x):return json.loads((base/(x+'.json')).read_bytes())
r=read('RESULTS')
assert all(hashlib.sha256((base/f).read_bytes()).hexdigest()==h for f,h in r['hashes'].items())
old=base.parent/'sequential_chained_rfl_v481';d=json.loads((old/'RESULTS.json').read_bytes())['hashes']
assert all(hashlib.sha256((old/f).read_bytes()).hexdigest()==h for f,h in d.items())
print('prior',len(d))
m=read('memory');g=read('tg')
for k in [0,1]:
 wins=fails=0
 for x,y in zip(m,g):
  for j in range(2,7):
   b=x['br'][j][k];w=y['br'][j]
   fails+=sum(l['y'] and not l['y'][2] or 0 for l in b['log'])
   i=w['qs'].index(b['opts'][b['held']]);wins+=sum(t[i][2] for t in w['panels'][2])
 print('stable',k,fails,wins)
for x,y in zip(m,g):
 for j,(b,_) in enumerate(x['br']):
  if b['commit']:
   w=y['br'][j];score=np.array(w['panels'][2])[:,:,2].sum(0)
   print('commit',x['r'],j,b['strata'],b['joint'],[score[w['qs'].index(b['opts'][b[key]])] for key in ('old','held')])
print('levels',Counter(len(b['strata']) for x in m for b,_ in x['br'] if b['frozen']))
del m,g
cs=Counter()
for x,y in zip(read('mechanism'),read('mg')):
 if not x['donor'] or x['entry']['y'][2]:continue
 arms=[x['branch'][k]['free']['q'] for k in ['full','wrong']]
 cs['different']+=arms[0]!=arms[1]
 for v in y['data']:
  p={tuple(q):u for q,u in v}
  if p[tuple(x['b'])]['y'][2]:continue
  a,b=[p[tuple(q)]['y'][2] for q in arms];cs['both']+=a*b;cs['full_only']+=a*(1-b);cs['wrong_only']+=b*(1-a)
print(cs)
cs=Counter()
for x,y in zip(read('challenge'),read('cg')):
 for t,b in enumerate(y['rows']):
  strict=[w[0] for w in b['wins'] if not w[1] and min(w[2:5])>=0]
  if set(strict).intersection(x['kept']):
   cs['other combo' if x['choice']>=0 else 'O' if x['deploy']==x['base'] else 'A' if x['deploy']==x['trial'] else 'other single']+=1
   if x['kept'][0] in strict:print('top1',x['r'],t+701,x['deploy'],x['trial'])
print(cs)
a=defaultdict(list);rows=[]
for g in read('sg'):
 point=Counter()
 for u in g['cf']:
  net=u['now']-u['ask'];e=u['value'][0]
  for key in [(g['pressure'][u['e']],int(u['combo'])),('left',int(u['left']//512)),('quarter',u['e']//2)]:
   a[key].append([1,net,e])
  point[u['e']]+=net
 rows.append((sum(point.values()),g['r'],point))
for k,v in a.items():print(k,np.round(np.sum(v,axis=0),3))
print('extremes',min(rows),max(rows),np.median([v for v,_,_ in rows]))
P=[];Y=[]
for row in read('netval'):
 for b in row['pairs']:
  P.append(b['value'][0])
  Y.append(np.mean([sum(t[1]==0 for t in u['trace'])-sum(t[1]==0 for t in v['trace']) for u,v in zip(b['now'],b['ask'])]))
print('scatter',np.std(P),np.std(Y),np.corrcoef(P,Y)[0,1])
z=read('streams');by=Counter()
for x,y in zip(z,read('sg')):
 for j,b in enumerate(x['arms'][0]):
  off=x['arms'][5][j];f=lambda b:sum(l['y'] and not l['y'][2] or 0 for l in b['log'])
  by['mode'+str(y['pressure'][j])]+=f(off)-f(b)
  by['quarter'+str(j//2)]+=f(off)-f(b)
print('vs_off',by)
x=z[33]
print('outlier',x['r'],[sum(u['e']==7 for u in read('sg')[33]['cf'])])
for k in (0,1,5):
 q=[f(b) for b in x['arms'][k]]
 print(k,q,sum(q))
