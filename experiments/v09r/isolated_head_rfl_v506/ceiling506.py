from language506 import *
from functools import lru_cache
from copy import copy
def prepare(r):
 z=native.schedule(r,'flow',1)[0];sp=task(r,0,11,z);o=trial(sp)
 h=dict(r=r,z=z,o=o,N=0,repairs=[],cost=len(o['state']))
 if o['bit']!=0:return h
 acts=rank(o,active(o));h['N']=len(acts)
 dist={}
 for a in acts:
  v=trial(sp,(a,));h['cost']+=len(v['state'])
  if v['bit'] in (1,2) and v['executed']!=o['executed']:
   sig=bytes(v['executed'])
   if sig not in dist:dist[sig]=(v,rank(v,active(v)))
   v,b=dist[sig];h['repairs'].append((a,v,b))
 return h
class Graph:
 # Compress identical dynamic states, NOT candidate programs.
 def __init__(self,sp):
  self.memo={};self.origin=self.node(W.v.Session(sp,W.v.Identity(),None))
 def node(self,e):
  k=(len(e.trace),e.heat,tuple(e.work),e.timely,e.intact)
  if k not in self.memo:
   fr=e.inspect()[0] if e.live else None
   self.memo[k]=[e,None if fr is None else (*fr.x[1:9],fr.t),None if fr is None else fr.base,{},None]
  return self.memo[k]
 def advance(self,n,a):
  if a not in n[3]:
   e=copy(n[0]);e.work=e.work.copy();e.trace=e.trace.copy()
   e.override=(len(e.trace),a);e.step()
   n[3][a]=self.node(e)
  return n[3][a]
 def possible(self,n):
  if n[4] is None:
   e=n[0]
   n[4]=bool(e.timely and e.intact and (not any(e.work) or (e.live and any(self.possible(self.advance(n,d)) for d in (3,2,1,0)))))
  return n[4]
def single(g,a):
 n=g.origin;t=[]
 while n[1] is not None:
  u=step(a,n[1],n[2]);t.append(u);n=g.advance(n,u)
 return int(n[0].finish().result),bytes(t)
def subsets(sp,record):
 g=Graph(sp);possible=g.possible(g.origin);o=single(g,())
 result=dict(o=o,possible=possible,a={},wins={},sufficient={},examples=[])
 if o[0]!=0 or not record['repairs']:return result
 for idx,(a,v,b) in enumerate(record['repairs']):
  r=single(g,(a,))
  if r[0] in (1,2) and r[1]!=o[1]:result['a'][idx]=r
 if not possible or not result['a']:return result
 U=list(dict.fromkeys(t for i in result['a'] for t in record['repairs'][i][2]))
 keys={q:i for i,q in enumerate(U)};bins={}
 for i,(a,j,lo,hi,d) in enumerate(U):
  # Each mask contains exactly the candidates issuing a particular requested override
  l=bins.setdefault((a,j),{})
  l.setdefault((lo,hi),[0]*4)[d]|=1<<i
 @lru_cache(None)
 def masks(a,j,x):
  m=[0]*4
  for (lo,hi),bits in bins.get((a,j),{}).items():
   if lo<=x<=hi:
    for d in range(4):m[d]|=bits[d]
  return m
 @lru_cache(None)
 def action_masks(r,x):
  m=[0]*4
  for j,w in enumerate(x):
   for d,v in enumerate(masks(r,j,w)):m[d]|=v
  return m
 def anywin(n,M,A):
  if not M or not g.possible(n):return 0
  if n[1] is None:return M
  base=step(A,n[1],n[2]);w=0
  for d,sel in enumerate(action_masks(n[2],n[1])):
   if d!=base and M&sel:
    w|=anywin(g.advance(n,d),M&sel,A);M&=~sel
  if M:w|=anywin(g.advance(n,base),M,A)
  return w
 n=g.origin;diff=0
 while n[1] is not None:
  for d,sel in enumerate(action_masks(n[2],n[1])):
   if d!=n[2]:diff|=sel
  n=g.advance(n,n[2])
 only=anywin(g.origin,diff,())
 groups={}
 @lru_cache(None)
 def partial(q):return single(g,(q,))[0] in (1,2)
 for i in result['a']:
  a,v,b=record['repairs'][i]
  if id(b) not in groups:groups[id(b)]=sum(1<<keys[q] for q in b)
  M=groups[id(b)]
  hit=anywin(g.origin,M,(a,))
  win=hit&diff&~only
  if hit:result['sufficient'][i]=hit.bit_count()
  if win:
   ids=[j for j,q in enumerate(b) if (win>>keys[q])&1 and partial(q)]
   if not ids:continue
   result['wins'][i]=ids
   if not result['examples']:
    q=b[ids[0]]
    traces=[trial(sp,u) for u in ((),(a,),(q,),(a,q))]
    assert [(f['bit'],bytes(f['executed'])) for f in traces]==[single(g,u) for u in ((),(a,),(q,),(a,q))]
    result['examples']=[i,ids[0],traces]
 return result
def assess(h):
 if h['o']['bit']!=0:return []
 return [subsets(task(h['r'],0,t,h['z']),h) for t in range(701,733)]
if __name__=='__main__':
 check('lockP.json');assert read('gateE.json')['passed']
 p=jobs(prepare,read('roots.json')['ceiling']);dump('P.plan',p)
 seal('P.seal',['P.plan','lockP.json'])
 put('P.open',dict(time=time.time(),seal=sha('P.seal')))
 dump('P.grade',jobs(assess,p));seal('P.finish',['P.open','P.grade'])
