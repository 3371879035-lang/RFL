"""Post-audit decomposition of sealed records only. Not a new policy or gate."""
from pathlib import Path
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from horizonaudit491 import read,dp
import numpy as np
q=read("quote")
assert q['stack']==[0,1]
coef=np.asarray(q['offset'])
sg=read('sg')
tg=read('tg')
for name in ('stream','00','10','01','11'):
 rows=[u for z in tg for u in z['factor_cf'][name]] if name!='stream' else [u for z in sg for u in z['cf']+z['skip_cf']]
 stats=defaultdict(Counter)
 for u in rows:
  x=u['x'];v=u['value'];raw=(v[-5]-coef@dp(x,0))/(1+coef[1]);shift=v[-5]-raw
  no_shift=v[2]-shift
  assert np.isclose(no_shift,raw+v[-4]+v[-3])
  for label in (('known_margin' if u['paid'] and v[2]-x[-2]*coef[15]<=0 else 'unused'),('paid' if u['paid'] else 'skip'), ('shift_buy' if no_shift<=0 else 'kept_buy') if u['paid'] else ('shift_skip' if no_shift>0 else 'kept_skip')):
   a=stats[label];a['n']+=1;a['raw']+=raw;a['new']+=v[-5];a['practice']+=u['now']-u['restore']
   a['net']+=u['now']-u['ask'];a['read']+=u['masked']-u['ask'];a['known']+=x[-2];a['shifted']+=x[-1]
   a['absent_known_bit']+=v[2]-x[-2]*coef[15]<=0
   a['mse0']+=(raw-u['now']+u['restore'])**2;a['mse1']+=(v[-5]-u['now']+u['restore'])**2
 for label,a in sorted(stats.items()):
  if label in ('paid','shift_buy','shift_skip','known_margin'):print(name,label,*[round(a[k],3) for k in ['n','known','shifted','raw','new','practice','net','read','mse0','mse1','absent_known_bit']])
c=Counter()
for z in sg:
 for block in z['backgrade']:
  for e in block:
   if not e.get('remainder'): continue
   h=e['remainder'];old,solo,k,plan=h['ids']
   def m(i):return np.array([[sum(v[1]==0 for v in path),path[0][1],w] for path,w in h['branches'][str(i)]])
   for nm,i in [('old',old),('solo',solo),('plan',plan)]:
    delta=m(i)-m(k)
    c[nm+'_fail']+=delta[:,0].sum();c[nm+'_first']-=delta[:,1].sum();c[nm+'_last']-=delta[:,2].sum()
print(c)
