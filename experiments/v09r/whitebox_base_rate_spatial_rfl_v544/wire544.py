from space544 import *
from concurrent.futures import ProcessPoolExecutor
import json
def test(i):
 r=root(21140000000000000,2,i);c=W.context(r);o=W.incumbent(c);q=o;H=[];n=dual=checks=0
 for t in range(3):
  v=play(c,t,q);H.append(packet(q,v,t));Q,e=proposals(H)
  if i<12:
   u=W.reference(c,t,q,receipt=True,detail=True)
   assert W.trim(v)==W.trim(u) and u['actions']==v['actions'],(r,t,q,W.trim(v),W.trim(u))
   n+=1;dual+=int(q[9]>=0)
  for p,ab in zip(Q,W.divergence(v,Q)):
   b=W.roll(c,t,p)
   assert ab==next(((j,x) for j,(x,y) in enumerate(zip(b['actions'],v['actions'])) if x!=y),(-1,-1))
   checks+=1
  if t==0:
   pairs=[]
   for p,(_,peak,j,_,_) in zip(Q[1:],e):
    if j<0:continue
    hh=(p[6]+int(v['spatial'][j,37]))%8
    pairs.append((p,W.setedit(o,(*v['path'][j],hh))))
  q=Q[1] if len(Q)>1 and (i+t)%2==0 else Q[-1]
 # cross-spawn and underlying map/mode shift: same source sites & target heading, only predicate and reference frame differ.
 results=[]
 for shift in (0,1):
  dest=W.context(r,1,shift);b=W.roll(dest,200,o)
  results.append([[int(W.roll(dest,200,p)['actions']!=b['actions']) for p in pair] for pair in pairs])
 return dict(root=r,ref=n,two=dual,replays=checks,paired=results)
if __name__=='__main__':
 with ProcessPoolExecutor(10) as pool:
  parity=list(pool.map(W.parity,[root(21140000000000000,1,i) for i in range(8)]))
  rows=list(pool.map(test,range(256)))
 with open('wire.json','x') as f:json.dump(dict(parity=parity,rows=rows),f)
 print(sum(x['frames'] for x in parity),sum(x['replays'] for x in rows),sum(x['two'] for x in rows))
