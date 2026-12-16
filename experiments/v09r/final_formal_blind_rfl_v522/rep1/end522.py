"""No change to learner or action semantics: archive three independent chain decisions."""
from core522 import *
from switch522 import decide

def propose(h,scene):
 o=h['o'];opts=h['first'][0]
 plans={}
 for arm in 'rsd':
  st=State(0,[],arm)
  st.observe((),o,False)
  first=st.estimate(opts,st.left)[:,11]
  a=opts[int(first.argmax())]
  v=play(scene,a)
  st.observe(a,v,False)
  Q=st.menu()
  out=st.estimate(Q,st.left)
  q,paid=st.choose()
  assert not paid and q in Q
  rec=dict(first=first,a=a,v=v,menu=Q,raw=out,pick=Q.index(q),final=q)
  if st.chain_ready():
   pool=[a+(b,) for b in active(v)]
   rec.update(pool=pool,w=st.estimate(pool,st.left)[:,11],ix=retrieve(st,pool))
   sel=decide(arm,out,Q,v['bit'])
   assert rec['pick']==sel['pick']
   rec.update(sel)
  if arm=='d':
   # Preserve the exact public view permitted to the independent summary network.
   rec['views']=[brief(history(st.M,0),st.query(Q,st.left))]
  plans[arm]=rec
 assert plans['r']['a']==h['a'] and plans['r']['v']==h['receipt']
 if 'pool' in plans['r']:
  assert plans['r']['menu']==h['terminal']['menu'] and plans['r']['pick']==h['terminal']['pick']
 return plans

def score(h):
 if h['o']['bit']!=0:return []
 out=[]
 for tape in range(701,733):
  scene=task(h['r'],0,tape,h['z'])
  # Deduplicate identical deterministic executions, but never share feedback across policies.
  cache={}
  for arm,z in h['chains'].items():
   for q in ((),z['a'],z['final'][1:],z['final']):
    if q not in cache:cache[q]=play(scene,q)
  out.append((tape,cache))
 return out
