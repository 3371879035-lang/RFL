from audit502 import *
from collections import Counter
def split(folder):
 m=Counter()
 for h,proof in zip(raw(folder/'T.cover'),raw(folder/'T.cgrade'),strict=True):
  if not proof:continue
  q=h['terminal']['menu'][h['terminal']['pick']]
  if len(q)!=2 or q[1][0:2]!=(1,2) or q[1][-1]!=2:continue
  m['roots']+=1
  for f in proof:
   o,a,b,u=f['decisions']['pick']
   if a['bit']!=3 or u['bit']==3:continue
   m['loss']+=1
   t=next(i for i,(s,l) in enumerate(zip(a['executed'],u['executed'])) if s!=l)
   x=a['state'][t];assert u['state'][t]==x
   m['diff_%s_%s'%(a['executed'][t],u['executed'][t])]+=1
   m['work_'+str(x[3])]+=1
   if x[3]<=1:
    m['no_extra_work']+=1
    if t+1<len(u['state']) and t+1<len(a['state']):
     m['heat_delta_'+str(u['state'][t+1][0]-a['state'][t+1][0])]+=1
     m['immediate_damage']+=int(not (u['state'][t+1][7]&2))
 return dict(m)
if __name__=='__main__':
 check('T.finish')
 a=split(Path('.'));print(a);save('heat.json',a)