from audit502 import *
from collections import defaultdict
def audit_choice(d):
 rows=read(d/'RESULTS.json')['T']['coverage']['details']
 m={x['root']:x for x in rows}
 group=defaultdict(lambda:np.zeros(7,int))
 for x,proof in zip(raw(d/'T.cover'),raw(d/'T.cgrade'),strict=True):
  if not proof:continue
  term=x['terminal'];q=term['menu'][term['pick']]
  if len(q)!=2:continue
  src,j,lo,hi,dest=q[1];v=x['receipt']
  diff=[dest-u for i,(a,b,u) in enumerate(zip(v['request'],v['state'],v['submitted'])) if a==src and lo<=(*b,i)[j]<=hi and dest!=u]
  row=m[x['r']]
  end=[z['decisions']['pick'] for z in proof]
  harmed=[t[-1]['bit'] for t in end if t[1]['bit']==3 and t[-1]['bit']!=3]
  assert len(harmed)==row['netRH'][1]
  for k in ['%d>%d'%(src,dest)]+(['axis'+str(j),'n'+str(len(diff)),'A'+str(q[0][:2]),'B'+str(q[1])] if (src,dest)==(1,2) else []):
   group[k]+=[1,*row['netRH'],row['pick'],*(harmed.count(u) for u in range(3))]
 return dict(sorted(group.items(),key=lambda item:-item[1][0]))
if __name__=='__main__':
 out={k:audit_choice(d) for k,d in [('v501',Path('../unified_deployment_rfl_v501')),('v502',Path('.'))]}
 save('actions.json',out)
 for k,r in out.items():print(k,[(a,b.tolist()) for a,b in r.items() if not a.startswith('B') or b[0]>=5])
