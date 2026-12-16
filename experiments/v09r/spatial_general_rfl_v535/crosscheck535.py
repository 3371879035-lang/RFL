# Public replay unit check, independent of every train and evaluation partition.
from train535 import *
if __name__=='__main__':
 rows=[]
 for i in range(32):
  r=root(DEV,87,i);c=W.context(r);o=W.incumbent(c);history=[];q=o
  for t in range(3):
   z=play(c,t,q);history.append(packet(q,z,t))
   Q,g=proposals(history)
   for j,(u,(a,b)) in enumerate(zip(Q,W.divergence(z,Q))):
    target=W.roll(c,t,u)
    dif=next(((l,h) for l,(k,h) in enumerate(zip(z['actions'],target['actions'])) if k!=h),(-1,-1))
    rows.append([r,t,j,a,b,*dif,int((a,b)==dif)])
   q=Q[-1]
 put('replay_check.json',rows)
 print(len(rows),sum(v[-1] for v in rows))
