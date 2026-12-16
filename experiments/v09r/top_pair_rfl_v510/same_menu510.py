"""Descriptive post-stop arithmetic only. No model or simulator calls."""
from audit510 import *
from collections import Counter
d={x['root']:x for x in read('RESULTS.json')['T']['coverage']['details']}
result={}
for name,score in [('accessible','accessibleY'),('sinfo','swins')]:
 groups={}; rawgap=0; postgap=0; arms=[Counter(),Counter()]
 for h,proof in zip(raw('T.cover'),raw('T.cgrade'),strict=True):
  if not proof:continue
  t=h['terminal'];b=t[name];e=d[h['r']]
  y=(np.asarray([u['menu_bits'] for u in proof])==3).sum(0)
  f,q=t['pick'],b['pick'];i,j=t['j'],b['j']
  assert y[f]==e['wins'][1] and y[q]==e[score]
  for arm,x,a in zip(arms,[i,j],[f,q]):
   arm.update(accept=int(a!=0),all_nominees=int(y[x]),chosen=int(y[a]),kept_effect=int(y[a]-y[x]))
  group='same' if f==q else 'both_swap' if f and q else 'full_only' if f else 'control_only'
  groups.setdefault(group,Counter()).update(n=1,gap=int(y[f]-y[q]),same_nom=int(i==j))
  rawgap+=int(y[i]-y[j]);postgap+=int(y[f]-y[q])
 result[name]=dict(full_control=arms,forced_nominee_gap=rawgap,actual_gap=postgap,group=groups)
print(result);save('same_menu.json',result)