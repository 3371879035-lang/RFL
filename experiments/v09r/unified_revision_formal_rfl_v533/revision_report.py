"""Post-stop, observed data only; no simulation, no prediction changes."""
from pathlib import Path
from collections import Counter
import pickle,json
import numpy as np
from scipy.stats import t
def read(s):return json.loads(Path('dev/'+s).read_bytes())
def hist(s):return pickle.loads(Path('dev/'+s).read_bytes())
def pair(x):
 n=len(x)
 if not n:return dict(n=0)
 x=np.array(x)/32;mu=x.mean();w=t.ppf(.975,n-1)*x.std(ddof=1)/n**.5 if n>1 else None
 return dict(n=n,net=round(32*sum(x)),pp=100*mu,lo=100*(mu-w) if w else None,hi=100*(mu+w) if w else None)
r=read('RESULTS.json')
out={}
for tag,key in [('T','coverage'),('C','chain')]:
 z=r[tag][key]['end2end'];plans={g['r']:g['chains'] for g in hist(tag+'.cover') if g['o']['bit']==0}
 d=z['details']
 assert len(d)==len(plans)
 out[tag]=p={}
 for k in 'rsd':
  p[k]={}
  for l in (0,1,2):
   arr=[row for row in d if int(row[k]['bit']).bit_count()==l]
   v=[row[k] for row in arr]
   a=[plans[row['root']][k] for row in arr]
   assert all((u['choice']=='A')==(h['pick']==0) for u,h in zip(v,a))
   inc=[u['F']-u['A'] for u in v]
   p[k][l]=dict(**pair(inc),rescue=sum(u['rescue'] for u in v),harm=sum(u['harm'] for u in v),strict=sum(bool(u['hit']) for u in v),switch=sum(bool(u['pick']) for u in a),forecast=sum(float(u['delta'])*32 for u in a if u['pick']),outcomes=dict(Counter('gain' if y>0 else 'loss' if y<0 else 'tie' for y,h in zip(inc,a) if h['pick'])))
  assert sum(u['net'] for u in p[k].values())==z['arms'][k]['F']-z['arms'][k]['A']
 for k in 'sd':
  groups={}
  for row in d:
   h=plans[row['root']]
   assert (h['r']['a']==h[k]['a'])==row['same_'+k]
   label='same_edit' if row['same_'+k] else 'same_execution' if h['r']['v']['executed']==h[k]['v']['executed'] else 'different_execution'
   groups.setdefault(label,[]).append(row)
  p['vs_'+k]={a:dict(first=pair([row['r']['A']-row[k]['A'] for row in b]),final=pair([row['r']['F']-row[k]['F'] for row in b])) for a,b in groups.items()}
  assert sum(g['final']['net'] for g in p['vs_'+k].values())==z['pair'][k]['net']
 print(tag,p['r'])
 print({a:{g:(v['first']['n'],v['first']['net'],v['final']['net']) for g,v in p['vs_'+a].items()} for a in 'sd'})
Path('revision_report.json').open('x').write(json.dumps(out,indent=1))
