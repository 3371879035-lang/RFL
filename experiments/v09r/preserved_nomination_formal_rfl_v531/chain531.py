import ensemble530
from general531 import *
from switch530 import decide
def propose(r):
 z=native.schedule(r,'flow',1)[0];ctx=task(r,0,11,z);o=play(ctx)
 h=dict(r=r,z=z,o=o,arms={})
 if o['bit']!=0:return h
 opts=[(a,) for a in active(o)]
 for arm in 'rsd':
  s=General(0,[],arm);s.observe((),o,False)
  first=s.estimate(opts,s.left)[:,11]
  a=opts[int(first.argmax())];v=play(ctx,a);s.observe(a,v,False)
  Q=s.menu();out=s.estimate(Q,s.left);flag=s.chain_ready()
  u=dict(a=a,v=v,Q=Q,out=out,partial=flag)
  if flag:
   for k,fn in [('base',decide),('new',selection)]:
    d=fn(arm,out,Q,v['bit']);u[k]=(d['j'],d['pick'])
  else:
   q,_=s.choose();u['base']=u['new']=(Q.index(q),Q.index(q))
  assert s.choose()==(Q[u['new'][1]],False)
  h['arms'][arm]=u
 return h
def score(h):
 if not h['arms']:return []
 rows=[]
 for t in range(701,733):
  ctx=task(h['r'],0,t,h['z']);cache={}
  for u in h['arms'].values():
   for j in u['base']+u['new']:
    q=u['Q'][j]
    for x in ((),u['a'],q[1:],q):
     if x not in cache:cache[x]=play(ctx,x)
  rows.append((t,cache))
 return rows
