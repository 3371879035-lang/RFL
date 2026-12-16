"""Post hoc diagnostics only. No environment/policy imports."""
import json
from pathlib import Path
def read(f):return (Path(__file__).resolve().parents[1]/f).read_text(encoding='utf8')
from collections import Counter
import numpy as np, math
def g(k):return json.loads(read(k+'.json'))
C=Counter();E=Counter()
for a,w in zip(g('challenge'),g('cg')):
 k=a['kept'];u=a['choice'];q=a['all']
 if u>=0:C['selected_resource']+=int(len(q[u])==13)
 for t,b in enumerate(w['rows']):
  if not b['fix']:continue
  s=set();st=set();h=set()
  for j,by,bo,ua,ub,away,avoid in b['wins']:
   s.add(j)
   if not by and min(ua,ub,bo)>=0:st.add(j)
   if j==u:print('win',a['r'],701+t,a['site'],a['trial'],a['deploy'],by,bo,ua,ub,'rank',k.index(j)+1)
  C['choseCombo']+=u>=0
  for key,r in [('any',s),('strict',st)]:
   m=len(r);n=len(q);l=len(k)
   if m:
    E[key+' random']+=1-math.comb(n-m,l)/math.comb(n,l)
    E[key+' uniform1']+=m/n
   if r&set(k):
    C[key+' kept and chose']+=int(u>=0)
    E[key+' random_kept1']+=len(r&set(k))/len(k)
    C[key+' #wins']+=len(r&set(k));C[key+' singleton']+=len(r&set(k))==1
   for h in (1,9,32,64):C[key+str(h)]+=bool(r&set(k[:h]))
print(C,E)

Z=g('memory');T=g('tg');nn=Counter();high=0
for i in range(8):
 wins=np.zeros(3,int);fail=wins.copy()
 for x,t in zip(Z,T):
  a,b=x['br'][i];u=t['br'][i];seq=[a,b]
  if i>=2:seq.append(x['nocert'][i-2])
  for j,r in enumerate(seq):
   z=u['qs'].index(r['opts'][r['held']])
   wins[j]+=sum(w[z][2] for w in u['panels'][2])
   fail[j]+=sum(v['y'] is not None and v['y'][2]==0 for v in r['log'])
  if a['frozen']:
   k='pair' if a['pairs'] else 'verify' if any(l['k']=='verify' for l in a['log']) else 'passive'
   nn[k,'n']+=1;nn[k,'comparable']+=bool(a['strata'])
   nn[k,'held']+=bool(a['strata'] and a['held']==a['frozen'][1])
   nn[k,'more']+=len(a['strata'])>1
   high=max(high,a['joint'])
 print(i,'wins',wins,'fail',fail)
print('memory',nn,high)
del Z,T
Z=g('netval')
for k in (0,1):
 U=[v for z in Z for v in z['pairs'] if v['x'][11]==k]
 def cost(r):return sum(y==0 for n,y in r['trace'])
 print('validation',k,len(U),np.mean([v['value'][0] for v in U]),np.mean([cost(a)-cost(b) for v in U for a,b in zip(v['now'],v['ask'])]),sum(v['value'][2]>0 for v in U))
Z=g('streams');T=g('sg')
for i in (0,1):
 d=Counter()
 for x,y in zip(Z,T):
  for j,b in enumerate(x['arms'][i]):
   for l in b['log']:
    if l['k']=='deploy':
     d[y['pressure'][j],'steps']+=l['n']
     d[y['pressure'][j],'fail']+=l['y'] is not None and l['y'][2]==0
    if l['k']=='probe':d['probe',l['cl']]+=1
 print(i,d)
print('matched full no combo',sum(z['arms'][0]==z['arms'][4] for z in Z))
