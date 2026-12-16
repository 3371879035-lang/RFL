"""Post-stop exploratory comparisons, no new scores."""
from audit545 import *
from collections import defaultdict
def calc(out):
 x=defaultdict(list)
 def pairs(j):return zip(gz(out/f'commit{j}.gz'),gz(out/f'grade{j}.gz'),strict=True)
 for r,y in pairs(2):
  diff={}
  for a in 'rsdx':
   u=stats(r,y,a);v=stats(r,y,'carry_'+a.upper())
   assert r[a][0]==r['carry_'+a.upper()][0]
   diff[a]={k:(v[k]-u[k])*(1 if k=='esc' else -1) for k in u}
  for k in ('fail','early','esc','time','repeat','switch','stable'):
   for m in ('all','held' if r['root']%2==0 else 'familiar'):
    for arm in 'rsdx':x[m+'_'+arm+'_'+k].append(diff[arm][k])
    x[m+'_did_'+k].append(diff['r'][k]-diff['s'][k])
 for row,y in pairs(1):
  if not all(sum(u)>=4 and sum(v)<=2 for u,v in y['evidence']):continue
  p=row['changed'][4];opt=y['options'];g=row['changed_nom']
  picks=np.array([sum(op['discover']) for op in opt]);conf=np.array([sum(op['confirm']) for op in opt])
  j=int(picks.argmax())
  for field,test in [('all',True),('nonzero',j>0 and j!=g),('base',j>0 and j!=g and row['changed'][2][j][:4]!=row['old'][:4]),('same_base',j>0 and j!=g and row['changed'][2][j][:4]==row['old'][:4]),('stayed',j==0),('agreed',j>0 and j==g)]:
   if not test:continue
   for tag,i in [('discovery',j),('nomination',g)]:
    x[field+'_'+tag+'_gain'].append(int(conf[i]-conf[0]))
    if i:
     d,c,u=p[i];D=sum(opt[i]['D']);C=int((np.array(opt[i]['confirm'])!=opt[0]['confirm']).sum())
     for key,val in zip(('pD','pC','pU','D','C','U','predGain'),(d*16,c*D,u*C,D,C,(int(conf[i]-conf[0])+C)//2,d*c*(2*u-1)*16)):
      x[field+'_'+tag+'_'+key].append(val)
   x[field+'_gap'].append(int(conf[j]-conf[g]))
 return {k:ci(v) for k,v in x.items()}
with open('contrast.json','x') as f:json.dump(calc(Path('dev')),f,indent=1)
