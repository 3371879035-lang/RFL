"""Held-out training checks only. No scoring until both parts are committed."""
from value498 import *
from coverage498 import greedy,signature
from ceiling498 import assess
def compete(s,pool,indices,summary=False):
 Q=[s.plan,()]
 for i in indices:Q.extend([pool[i][1:],pool[i]])
 Q=list(dict.fromkeys(Q))
 raw=head(load(s.name),history(s.M,s.j),s.query(Q,s.left),summary)
 val=raw[:,9].copy();val[0]=0;val[raw[:,2]<raw[0,2]]=-np.inf
 ref=int(val.argmax())
 # Rank conditional net gains in the diagnostic panel only.
 p=prob(raw[:,2]);gain=p-p[0]
 utility=gain.copy()
 for i,q in enumerate(Q):
  if len(q)==2:utility[i]=gain[i]*prob(raw[i,11])
  # O, A and single B use ordinary dual-success gain.
 return dict(menu=Q,raw=raw,ref=ref,pick=int(utility.argmax()))
def proposals(r):
 z=native.schedule(r,'flow',1)[0];ctx=task(r,0,11,z)
 o=play(ctx);s=State(0,[],'r');s.observe((),o,False)
 opts=[(a,) for a in active(o)];p=s.estimate(opts,s.left)[:,11]
 a=opts[p.argmax()];v=play(ctx,a);s.observe(a,v,False)
 pool=[a+(b,) for b in active(v)];w=s.estimate(pool,s.left)[:,11]
 indices=greedy(w,v,pool,read('coverage.json')['table']) if v['bit'] in (1,2) else np.argsort(-w,kind='stable')[:7].tolist()
 final=compete(s,pool,indices)
 return dict(terminal=final,r=r,z=z,o=o,receipt=v,a=a,first=(opts,p),second=(pool,w),coverage=indices)
def cover(r):
 z=native.schedule(r,'flow',1)[0];o=play(task(r,0,11,z))
 if o['bit']!=0:return dict(r=r,o=o)
 return proposals(r)
def scorecover(h):
 if h['o']['bit']!=0 or h['receipt']['bit'] not in (1,2):return []
 a=h['a'];rec=h['receipt']
 if not any(u!=v for u,v in zip(h['o']['executed'],rec['executed'])):return []
 cases=[(a[0],rec,[q[1] for q in h['second'][0]])]
 proof=assess(dict(r=h['r'],z=h['z'],o=h['o'],repairs=cases))
 u=h['terminal'];qs=u['menu']
 for t,fs in enumerate(proof,701):
  sp=task(h['r'],0,t,h['z'])
  fs['decisions']={key:[play(sp,q) for q in ((),a,qs[u[key]][1:],qs[u[key]])] for key in ('pick','ref')}
 return proof
def select(r):
 rows=sample((r,'final'))
 for g in rows:
  g['records']=[(c,vars(s),w) for c,s,w in g['records']]
  free=simulate((r,g['name'],False,'direct'))
  g['free']=free['blocks']
 return rows
def valid(group):
 ret=[]
 for g in group:
  data=[]
  for c,attrs,w in g['records']:
   s=State(c[1],[],g['name']);s.__dict__.update(attrs)
   data.append(fork(c,s,w,4))
  ret.append(data)
 return ret
if __name__=='__main__':
 check('lockT.json')
 roots=read('roots.json')
 cv=jobs(cover,roots['cover_test']);dump('T.cover',cv)
 val=jobs(select,roots['value_test']);dump('T.plan',val)
 seal('T.seal',['lockT.json','T.cover','T.plan'])
 put('T.open',dict(time=time.time(),seal=sha('T.seal')))
 dump('T.cgrade',jobs(scorecover,cv))
 dump('T.grade',jobs(valid,val))
 seal('T.finish',['T.open','T.grade','T.cgrade'])
