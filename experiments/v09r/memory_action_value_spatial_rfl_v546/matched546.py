"""Post-seal, no policy imports. Conditional on failure, not an extra gate."""
from audit546 import *
from collections import defaultdict,Counter
from scipy.stats import binomtest
def analyze(path):
 group=defaultdict(lambda:defaultdict(list));pairs=[];matrix=Counter()
 for a,b in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  expired=all(sum(u)>=4 and sum(v)<=2 for u,v in b['evidence'])
  old=a['old'];r=a['r'];maps=('all','familiar' if r%2 else 'held')
  if expired:
   z0,z1=a['stable'],a['changed']
   e,f=[z[1][2][2] for z in (z0,z1)]
   matrix[f"{e}{f}-{int(z0[0]!=old)}{int(z1[0]!=old)}"]+=1
   if e==f==0:assert a['matched_t']==60000
  if 'matched' not in a:continue
  us=a['matched'];seen=b['matched']
  assert all(not v[1][2][2] for v in us)
  t=a['matched_t'];delta=[sum(u[1])-sum(u[0]) for u in seen]
  s,w=[int(v[0]!=old) for v in us]
  pairs.append(dict(root=r,strict=expired,t=t,stable=us[0],shift=us[1],old=old,stable_switch=s,changed_switch=w,stable_gain=delta[0],changed_gain=delta[1],scores=seen))
  if not expired:continue
  for m in maps:
   for grp in (('first','extended') if t==60000 else ('extended',)):
    g=group[m+'_'+grp]
    for key,val in zip(('stable','changed','rate_diff','stable_net','changed_net','net_diff','time_diff','bitmatched'),[s,w,w-s,*delta,delta[1]-delta[0],us[1][1][1]-us[0][1][1],int(us[0][1][2]==us[1][1][2])]):g[key].append(val)
 out={}
 for k,y in group.items():
  e={name:ci(val) for name,val in y.items()}
  u,t,v=e['rate_diff']['wtl']
  out[k]=dict(**e,exact_p=binomtest(u,u+v).pvalue if u+v else 1.)
 return dict(metrics=out,first_matrix=matrix,all_matched=pairs)
def flip(path):
 groups=defaultdict(Counter)
 for a,b in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  expired=all(sum(u)>=4 and sum(v)<=2 for u,v in b['evidence'])
  q,v,Q,_,p=a['changed'];j=a['changed_nom']
  if not j:continue
  assert q==Q[a["changed_mem"]["M"] if a["changed_mem"]["use"] else a["changed_mem"]["O"]]
  obs=b['options'][j]
  c=np.not_equal(obs['confirm'],b['options'][0]['confirm']).sum()
  d=sum(obs['D']);pr=p[j][1];cal=a['nominal_flip']
  for tag in ('all','held' if a['r']%2==0 else 'familiar'):
   for name in ['changed']+(['strict'] if expired else []):
    for how in ['nominee']+(['accepted'] if q==Q[j] else []):
     g=groups[tag+'_'+name+'_'+how];g.update(n=1,D=d,C=int(c),raw=d*pr,adjusted=d*cal)
 return groups
if __name__=='__main__':
 result={s:dict(**analyze(Path(s)),flip=flip(Path(s))) for s in ('dev','formal') if Path(s).exists()}
 with open('matched.json','x') as f:json.dump(result,f,allow_nan=False)
