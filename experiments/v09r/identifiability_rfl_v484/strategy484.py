"""Three contrasts. Exploration randomization is used only inside training roots."""
import copy
from loop484 import *
def trace(a):
 return [[l['n'],l['y'][2] if l['y'] else None] for l in a['log']]
def rollout(r):
 role=roles[(r//2)%2];m=blank();direct=blank();data=[]
 for j in range(8):
  c=context(r,j,int(j>=4));vis=7-j;before=copy.deepcopy(m)
  now=policy(c,role,direct,None,visits=vis,mode='off')
  ask=policy(c,role,m,None,visits=vis,mode='collect')
  rows=[z for z in ask['log'] if z['k']=='probe'];assert len(rows)<=1
  alt=ask;rec=None
  if rows:
   # matched same state without probe (keeps independent review rights)
   l=rows[0];alt=policy(c,role,before,None,visits=vis,mode='off')
   p=lambda b:[(k['n'],k['i'],k['y']) for k in b['log'] if k['t']<l['t']]
   assert p(ask)==p(alt)
   rec=dict(x=l['decision']['x'],t=l['t'],pre=digest(p(alt)))
  data.append([trace(now),trace(ask),trace(alt),rec])
 return dict(r=r,role=role,blocks=data)
if __name__=='__main__':
 with ProcessPoolExecutor(14) as ex:
  data=[]
  for u in ex.map(rollout,roots('strategy')):
   data.append(u)
   if len(data)%64==0:print(len(data),time.ctime(),flush=True)
  put('strategy.json',data)