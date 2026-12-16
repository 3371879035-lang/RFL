from stats528 import raw,ci,chain,check
from verifyTick import budget
import numpy as np
def metrics(g,x):
 n,loss,cost,fail=budget(g)
 early=sum(loss[:2]);wins=(x==3).sum(1)
 reach=next((84*(i+1) for i in range(2,8) if min(wins[i-2:i+1])>=8),672)
 rec=opp=0;seen=set()
 for b,w in zip(g['blocks'],x):
  q,v,paid=b['log'][0];assert not q and not paid
  er=v['bit']
  if er!=3:
   if er in seen:
    rec+=int((w==er).sum());opp+=16
   seen.add(er)
 return dict(failure=sum(loss),early=early,win=wins.sum(),time=reach,rec=rec,opp=opp,steps=cost,trialfail=fail,episodes=n,deploy=sum(loss)-fail)
def verify(roots):
 hashes=chain('B')
 rows=raw('B.plan');grades=raw('B.grade')
 assert [d[0]['r'] for d in rows]==roots['B']
 rep=[]
 names=['rfl','strong','masked']
 for group,(x,N) in zip(rows,grades,strict=True):
  assert x.shape==(3,8,16) and x.min()>=0 and x.max()<=3
  assert len(set(d['r'] for d in group))==1 and [(d['name'],d['ab']) for d in group]==[('r','full'),('s','full'),('r','masked')]
  assert all([b['log'][0] for b in d['blocks']]==[b['log'][0] for b in group[0]['blocks']] for d in group)
  m=[metrics(d,v) for d,v in zip(group,x)]
  assert len(set(d['opp'] for d in m))==1
  assert not any(d["steps"] for d in m)
  rep.append(m)
 def sums(a):
  return {name:{k:sum(m[j][k] for m in a) for k in a[0][j]} for j,name in enumerate(names)}
 delta={name:{k:ci([(m[j][k]-m[0][k])*(-1 if k=='win' else 1) for m in rep],2 if k=='failure' else 1) for k in rep[0][0]} for j,name in enumerate(names) if j}
 c=delta['strong'];g=dict(total=c['failure']['lo']>0,ablation=delta['masked']['failure']['lo']>0,early=c['early']['mean']>0,win=c['win']['mean']>0,rec=c['rec']['mean']>0,time=c['time']['mean']>0)
 assert all(m[0]['failure']==m[0]['deploy'] and m[1]['failure']==m[1]['deploy'] for m in rep)
 return dict(density=[sum(m[i]['deploy'] for m in rep)*1000/(672*len(rep)) for i in range(3)],hashes=hashes,gates=g,arms=sums(rep),rate225=sums(rep[::2]),rate400=sums(rep[1::2]),delta=delta,details=rep,score_steps=sum(d[1] for d in grades))
