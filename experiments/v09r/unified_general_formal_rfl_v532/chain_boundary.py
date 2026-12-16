"""Post-stop descriptive decomposition only. Each stratum is defined by the RFL first receipt."""
from pathlib import Path
import numpy as np
from scipy.stats import nct,t
import json
r=json.loads(Path('dev/RESULTS.json').read_bytes())
assert r['decision']=='STOP_POWER'
out={}
for tag,name in [('T','coverage'),('C','chain')]:
 h=r[tag][name];z=h['end2end'];d=z['details'];sub={}
 for state in range(4):
  rows=[x for x in d if x['r']['bit']==state];stats={}
  for arm in 'rsd':
   m=z['by_r_first'][str(state)][arm]
   assert m['n']==len(rows)
   assert m['F']-m['A']==m['rescue']-m['harm']
   stats[arm]={k:m[k] for k in ('A','F','rescue','harm','action','n')}
  for arm in 'sd':
   v=np.array([x['r']['F']-x[arm]['F'] for x in rows])
   mu=z['pair'][arm]['net']/z['n']
   sq=sum((v-mu)**2)
   den=sum((x['r']['F']-x[arm]['F']-mu)**2 for x in d)
   stats['vs'+arm]=dict(delta=int(v.sum()),first=stats['r']['A']-stats[arm]['A'],SS_share=float(sq/den))
  sub[str(state)]=stats
 for a in 'sd':
  assert sum(s['vs'+a]['delta'] for s in sub.values())==z['pair'][a]['net']
  assert np.isclose(sum(s['vs'+a]['SS_share'] for s in sub.values()),1)
 out[tag]=dict(by_r_receipt=sub,fixed_A={k:sum(s['AO'][0] if k=='A' else s['wins'][1] if k=='rr' else s[k] for s in h['details']) for k in ('A','rr','accessibleY','reverseY','ordinaryY','swins')})
p=r['power']['tests']['mechanism']['chain_d'];a=p['alpha'];obs=p['observed']
def power(n,ratio=1.):return float(nct.sf(t.isf(a,n-1),n-1,n**.5*.5*obs['mean']*ratio/obs['sd']))
n=obs['n']*2;lo,hi=0.,10.
for _ in range(60):
 m=(lo+hi)/2
 if power(n,m)<.8:lo=m
 else:hi=m
assert abs(power(n)-p['at4096'])<1e-10
out['chain_d_budget']=dict(valid_at_budget=n,power=power(n),required_standardized_ratio=hi,same_sd_required_mean=obs['mean']*hi,same_mean_required_sd=obs['sd']/hi)
print(out['chain_d_budget'])
for tag in ('T','C'):print(tag,[(k,z['vsd'],z['vss']) for k,z in out[tag]['by_r_receipt'].items()])
Path('chain_boundary.json').open('x').write(json.dumps(out,indent=1))
