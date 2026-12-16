"""Read-only decomposition of already chosen actions on partial-progress roots."""
from audit544 import *
from collections import defaultdict
def summarize(path):
 rows=[];g=defaultdict(list)
 for a,b in zip(gz(path/'commit0.gz'),gz(path/'grade0.gz'),strict=True):
  if 'a' not in a: continue
  v=a['a'];o=a['o']
  if o[2][2] or v[2][2] or not (v[1]>o[1] or any(v[2][k]>o[2][k] for k in [0,1])): continue
  q=a['q'];n=a['menu'].index(q);d,c,u=a['triplet'][n]
  y=np.array(b['q'])[:,2]-np.array(b['a'])[:,2]
  tag='keep' if not n else 'rollback' if q==o[0] else 'newbase' if q[:4]!=v[0][:4] else 'samebase'
  entry=dict(root=a['r'],kind=tag,forecast=24*a['challenge']['profit'] if n else 0,real=int(sum(y)),rescue=int(sum(y>0)),harm=int(sum(y<0)))
  rows.append(entry)
  for key in [tag,'revised' if n else 'kept','duration_only' if not any(v[2][k]>o[2][k] for k in [0,1]) else 'axis_improved']:g[key].append(entry)
 def agg(data):
  return {k:ci([r[k] for r in data]) for k in ('forecast','real','rescue','harm')}
 groups={k:agg(z) for k,z in g.items()}
 revised=sorted(g['revised'],key=lambda v:v['forecast'])
 for i,z in enumerate(np.array_split(revised,4)):groups['Q'+str(i+1)]=agg(z)
 cal={}
 for arm in 'rsdx':
  with np.load(path/f'cal{arm}.npz') as z:
   y=z['rows'];pred=z['pred'][:,2]
   for j in range(2):
    pick=y[:,1]==j
    val=y[pick,4]
    cal[arm+str(j)]=dict(raw=float(val[y[pick,3]>0].sum()),typed=float(val[pred[pick]>0].sum()))
 return dict(groups=groups,rows=rows,cal=cal)
with open('hold.json','x') as f:json.dump({p:summarize(Path(p)) for p in ['dev','formal'] if Path(p).exists()},f,indent=1)
