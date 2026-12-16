"""Descriptive analyses of stored T forecasts, no new environment interactions."""
from audit510 import *
from collections import Counter
z=read('RESULTS.json')['T']['coverage']['details']
lookup={x['root']:x for x in z}
out={};groups={}
for row in raw('T.cover'):
 if row['r'] not in lookup:continue
 t=row['terminal'];s=t['ordinary'];e=lookup[row['r']]
 if t['pick']==0 and s['pick']!=0:
  action=s['menu'][s['pick']]
  tag='absent' if action not in t['menu'] else ('nominated' if action==t['menu'][t['j']] else 'present_not_nominated')
  groups.setdefault(tag,Counter()).update(n=1,net=e['ordinaryY']-e['wins'][1])
out['strong_only']=groups
for k in ('Summary','Mismatch'):
 a=[]
 for g,b in zip(raw('T.transfer'),raw('T.grade'),strict=True):
  if k not in g['pred']:continue
  p,q=[g['pred'][v][g['f'],2] for v in ['Full',k]]
  y=b[0][:,g['f'],2].astype(float);j=p.argmax();l=q.argmax()
  if j==l:continue
  diff=y[:,j]-y[:,l];u=p[j]-p[l];v=q[l]-q[j]
  a.append([diff.sum(),24*u,24*v,((v+diff)**2-(u-diff)**2).mean()])
 d=np.array(a);out[k]=dict(n=len(d),net=d.sum(0)[:3],pair_error_gain=ci(d[:,3]))
save('boundary.json',out)
print(out)
