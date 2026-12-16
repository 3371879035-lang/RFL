"""Separate, pre-alignment scope probe and all-candidate training labels."""
from core534 import *
from ceiling534 import Graph,single

def entry(r):
 sp=task(r,0,11,native.schedule(r,'flow',1)[0])
 o=play(sp)
 h=dict(r=r,o=o)
 if o['bit']==0:h['Q']=[(c,) for c in active(o)]
 return h

def probe(r):
 h=entry(r)
 if 'Q' not in h:return h
 s=State(0,[],'r1');s.observe((),h['o'],False)
 Q=h['Q'];p=s.estimate(Q,s.left)[:,11]
 local=max((i for i,(q,) in enumerate(Q) if q[2:4]!=(-100,100)),key=p.__getitem__)
 a=Q[local][0]
 broad=max((i for i,(q,) in enumerate(Q) if q[2:4]==(-100,100) and (q[0],q[-1])==(a[0],a[-1])),key=p.__getitem__)
 sp=task(r,0,11,native.schedule(r,'flow',1)[0])
 pair=[]
 for j in [broad,local]:
  x=s.clone();q=Q[j];v=play(sp,q);x.observe(q,v,False)
  f,paid=x.choose();assert not paid
  pair.append(dict(j=j,a=q,v=v,menu=x.menu(),f=f))
 h.update(pair=pair,score=p)
 return h

def measure(h):
 if 'pair' not in h:return None
 r=h['r'];z=native.schedule(r,'flow',1)[0]
 return [[play(task(r,0,t,z),b[k]) for b in h['pair'] for k in ('a','f')] for t in range(801,833)]

def score_all(h):
 if 'Q' not in h:return None
 r=h['r'];z=native.schedule(r,'flow',1)[0];Q=h['Q']
 bits=[];steps=0
 for t in range(801,833):
  g=Graph(task(r,0,t,z))
  trials=[single(g,q) for q in Q]
  for j in (0,len(Q)-1):
   v=play(task(r,0,t,z),Q[j])
   assert trials[j]==(v['bit'],bytes(v['executed']))
  bits.append([v[0] for v in trials]);steps+=sum(len(v[1]) for v in trials)
 return np.asarray(bits,np.uint8),steps

def inputs(h,bits):
 if 'Q' not in h:return None
 s=State(0,[],None);s.observe((),h['o'],False)
 Q=h['Q'];x=s.query(Q,s.left)
 return history(s.M,0),x,(bits[0]==3).mean(0).astype('f')

if __name__=='__main__':
 check('lockScope.json')
 m=read('roots.json')
 cases=jobs(probe,m['scope_check']);dump('S.plan',cases)
 train=jobs(entry,m['scope']);dump('S.pool',train)
 import loop534
 rows,picks=loop534.prepare(train)
 seal('S.seal',['L.seal','L.open','L.fit','L.decisions','lockScope.json','S.plan','S.pool'])
 put('S.open',dict(time=time.time(),seal=sha('S.seal')))
 loop534.evaluate(rows,picks)
 dump('S.grade',jobs(measure,cases))
 ys=jobs(score_all,train);dump('S.labels',ys)
 dump('S.data',[inputs(h,y) for h,y in zip(train,ys,strict=True) if y is not None])
 seal('S.finish',['L.data','L.final','S.open','S.grade','S.labels','S.data'])
