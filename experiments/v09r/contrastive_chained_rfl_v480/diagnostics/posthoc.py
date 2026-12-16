"""After gate decision only. No policy import or new sampling."""
import numpy as np,json,hashlib
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parents[1]
def read(s):return json.loads((base/(s+'.json')).read_bytes())
r=read('RESULTS')
assert all(hashlib.sha256((base/f).read_bytes()).hexdigest()==d for f,d in r['hashes'].items())
for role in (0,1):
 print("calibration actual probe actions",role,[sum(l['k']=='probe' for z in read('live'+str(k)) for l in z['arms'][role]) for k in range(3)])
s=read('streams')
for j in [0,1]:
 rows=[l["decision"]["value"] for x in s for b in x["arms"][j] for l in b["log"] if l.get("decision")]
 a=np.array(rows)
 mu,se,gain,esc,es=a[:,:5].T
 print('chosen',len(a),'net>0',sum(mu>0),'after shrink',sum(mu>se),'safe_escape',sum(esc+es>=0),'picked',sum(gain>0),'mean',a.mean(0)[:8])
del s
ct=Counter()
for x,y in zip(read('challenge'),read('cg')):
 for b in y['rows']:
  if not b['fix']:continue
  strict=[v[0] for v in b['wins'] if not v[1] and min(v[2:5])>=0]
  if not set(x['kept']).intersection(strict):continue
  ct['passed' if x['choice'] in strict else 'other_AB' if x['choice']>=0 else 'outside']+=1
  if x['choice'] in strict:print('witness',x['r'],x['trial'],x['deploy'],b['O']['n'],b['A']['n'],b['ot'],next(v for v in b['wins'] if v[0]==x['choice']))
print(ct)
m=read("memory");grade=read("tg")
keep=[b for x in m for b,_ in x['br'] if b['frozen']]
print('frozen',len(keep),'joint',sum(bool(b['strata']) for b in keep),'max',max(b['joint'] for b in keep))
print(Counter(l['k'] for b in keep for l in b['log']))
for key in [0,1]:
 hits=0
 for x,g in zip(m,grade):
  for j in range(2,7):
   b=x['br'][j][key];w=g['br'][j];i=w['qs'].index(b['opts'][b['held']])
   hits+=sum(o[i][2] for o in w['panels'][2])
 print('stable',key,'fails',sum(not l['y'][2] for x in m for p in x['br'][2:7] for l in p[key]['log'] if l['y']),'escapes',hits)
# Replay optimistic feasibility at each logged opportunity. No reviews actually taken.
def draws(rng,c,cells):
 if cells:
  a=rng.dirichlet(np.array(cells)+.5,8192);return a[:,1]-a[:,2]
 n,x,m,y=c;return rng.beta(y+.5,m-y+.5,8192)-rng.beta(x+.5,n-x+.5,8192)
def post(prev,mu,tau,ct,cell):
 rng=np.random.default_rng(480);prec=1/tau**2;rhs=0
 for _,v,cc,zz in prev:
  d=draws(rng,cc,zz);w=1/(d.var()+tau*tau);prec+=w;rhs+=w*(d.mean()-v)
 d=draws(rng,ct,cell);w=np.exp(-.5*(d-mu-rhs/prec)**2/(tau*tau+1/prec))
 return w@(d>.05)/w.sum()
stats=[]
for x in m:
 hist=[]
 for b,_ in x['br'][2:7]:
  if not b['frozen']:continue
  nom,j,mu,tau=b['frozen'];i=b['old'];tag=[b['signatures'][h] for h in [i,j]]
  prev=[u for key,u in hist if key==tag and u[0]>nom]
  if b['strata']:
   assert prev==b['strata'][:-1]
   hist.append((tag,b['strata'][-1]))
  pair=[];single=[]
  for t,l in enumerate(b['log']):
   if not t or l['left']<256:continue
   def obs(k):
    a=[u for u in b['log'][1:t] if u['i']==k]
    return len(a),sum(u['y'][2] for u in a)
   n,a=obs(i);v,d=obs(j);left=l['left']//256
   for k in range(1,left//2+1):pair.append(post(prev,mu,tau,[],[0,k,0,0]))
   for k in range(1,min(left,abs(n-v))+1):single.append(post(prev,mu,tau,[n,a,v+k,d+k] if n>v else [n+k,a,v,d],[]))
  stats.append([max(pair,default=0),max(single,default=0)])
a=np.array(stats)
print('future reuse',len(a),'evaluated',(a>0).sum(0),'highest optimistic posterior',a.max(0),'feasible',(a>=.95).sum(0),'any',sum(a.max(1)>=.95))
