"""Post-stop; held-out shared top pair slate. Not a new gate."""
from audit529 import *
from itertools import combinations
assert read('RESULTS.json')['decision']=='STOP_B'

rows=[]
for h,g in zip(raw('scope/Chain.plan'),raw('scope/Chain.grade'),strict=True):
 if not g:continue
 res=[]
 for mode in ['base','pair']:
  rec=h['chains'][mode+'r']
  logits=rec['first'].astype(float)
  p=1/(1+np.exp(-np.clip(logits,-30,30)))
  vals=[]
  for ids in h['ids']:
   y={j:np.mean([d[h['Q'][j]]['bit']==3 for _,d in g]) for j in ids}
   diffs=np.array([(p[i]-p[j],y[i]-y[j]) for i,j in combinations(ids,2)])
   a,b=diffs.T
   vals.append([np.mean(b*b),np.mean(2*a*b),np.mean(a*a),np.mean((a-b)**2),y[max(ids,key=lambda j:logits[j])]])
  res.append(np.mean(vals,0))
 rows.append(res)
x=np.array(rows)
assert np.allclose(x[:,:,0]-x[:,:,1]+x[:,:,2],x[:,:,3])
assert np.allclose(x[:,:,3].mean(0),[q['mse'] for q in read('scope/result.json')['chain']])
m=dict(columns=['truth2','2*prediction*truth','prediction2','mse','top_within_group'],means=x.mean(0),delta=[ci(v) for v in (x[:,1]-x[:,0]).T])
save('scope_extra.json',m)
print(m)
