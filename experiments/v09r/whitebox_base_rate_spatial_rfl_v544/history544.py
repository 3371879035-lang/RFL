"""Compare complete warm log and actual retained window; no extra simulations."""
from audit544 import *
from collections import defaultdict
def group(path):
 table=defaultdict(list)
 for a,y in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  if not all(sum(x)>=4 and sum(z)<=2 for x,z in y['evidence']):continue
  h=[u for u in a['warm'] if u[2] is not None]
  old=a['old'];prior=[u for u in h[-9:] if u[0]==old]
  wins=sum(u[2][2] for u in prior)
  d=a.get('changed_decision');g=a['changed_nom'];idx=a['changed'][2].index(a['changed'][0])
  assert a['changed_invalid'][1]==(wins>0)
  tag='first' if not prior else 'verified' if wins else 'other'
  assert (d is None and len(a['changed'][2])==1) or d['key']==tag+'1'
  c=np.array([sum(x['confirm']) for x in y['options']]);j=np.argmax([sum(x['discover']) for x in y['options']])
  val=dict(stable=int(a['stable'][0]!=old),switch=int(idx>0),discovery=int(c[j]-c[0]),nom=int(c[g]-c[0]),final=int(c[idx]-c[0]))
  for t in [tag,'multi_win' if wins>=2 else 'below_two','never_in_warm' if not any(u[0]==old for u in h) else 'warm_visit']:
   table[t].append(val)
 return {k:dict(n=len(v),**{s:sum(x[s] for x in v) for s in v[0]}) for k,v in table.items()}
with open('history.json','w') as f:json.dump({p:group(Path(p)) for p in ('dev','formal') if Path(p).is_dir()},f,indent=1)
