"""Held-out training chain: fix A and v, cross both retrievers with both selectors."""
from core513 import *
from mix513 import menu
from ceiling513 import Graph,single
from switch513 import decide

def start(r):
 law=native.schedule(r,'flow',1)[0]
 scene=task(r,0,11,law);o=play(scene)
 h=dict(r=r,o=o)
 if not o['bit']:
  st=State(0,[],'r');st.observe((),o,False)
  opts=[(q,) for q in active(o)]
  scores=st.estimate(opts,st.left)[:,11]
  a=opts[scores.argmax()]
  h.update(opts=opts,scores=scores,a=a,v=play(scene,a))
 return h

def propose(h):
 r=h['r'];o=h['o']
 if o['bit'] or h['v']['bit'] not in (1,2) or h['v']['executed']==o['executed']:return None
 a,v=h['a'],h['v']
 pool=[a+(b,) for b in active(v)]
 states={};scores={};slots={};cells={}
 for name in 'rsd':
  st=states[name]=State(0,[],name)
  st.observe((),o,False);st.observe(a,v,False)
  if name!='d':
   scores[name]=st.estimate(pool,st.left)[:,11]
   slots[name]=retrieve(st,pool)
 for row in 'rs':
  for col in ('rsd' if row=='r' else 'rs'):
   st=states[col]
   Q=menu(st,pool,slots[row])
   out=st.estimate(Q,st.left)
   cells[row+col]=dict(raw=out,menu=Q,**decide(col,out,Q,v['bit']))
 return dict(r=r,pool=pool,scores=scores,slots=slots,cells=cells)

def plan(h):
 first=start(h['r'])
 assert first['o']==h['o']
 fixed=propose(h)
 same=h.get('a')==first.get('a')
 if same:assert h.get('v')==first.get('v')
 return first,fixed,fixed if same else propose(first)
def gradeone(p):
 if p is None:return None
 r=p['r'];z=native.schedule(r,'flow',1)[0]
 Q=list(dict.fromkeys(q for item in p['cells'].values() for q in item['menu']))
 return Q,[[single(graph,q) for q in Q] for graph in (Graph(task(r,0,t,z)) for t in range(801,833))]
def grade(p):
 _,f,u=p
 a=gradeone(f)
 return a,a if u is f else gradeone(u)
