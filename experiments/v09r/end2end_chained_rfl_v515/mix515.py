"""Uniform training roots, fixed earlier shared checkpoints, no label-conditioned proposal."""
from core515 import *

from ceiling515 import Graph,single
def menu(s,pool,indices):
 q=[s.plan,()]
 for j in indices:q.extend([pool[j][1:],pool[j]])
 assert len(set(q))==len(q)==16
 return q
def build(r):
 z=native.schedule(r,'flow',1)[0];ctx=task(r,0,11,z);o=play(ctx)
 g=dict(r=r,o=o)
 if o['bit']!=0:return g
 s=State(0,[],'r1' if r%2==0 else 's1')
 s.observe((),o,False)
 candidates=[(a,) for a in active(o)];a=candidates[int(s.estimate(candidates,s.left)[:,11].argmax())]
 v=play(ctx,a);s.observe(a,v,False);g.update(a=a,v=v)
 if v['bit'] not in (1,2) or v['executed']==o['executed']:return g
 pool=[a+(b,) for b in active(v)];w=s.estimate(pool,s.left)[:,11]
 ix=retrieve(s,pool)
 Q=menu(s,pool,ix)
 g.update(q=Q,m=history(s.M,0),x=s.query(Q,s.left))
 return g
def measure(g):
 if 'q' not in g:return None
 r=g['r'];z=native.schedule(r,'flow',1)[0]
 bits=[];steps=0;strict=[]
 for t in range(801,833):
  graph=Graph(task(r,0,t,z))
  result=[single(graph,q) for q in g['q']]
  bits.append([x[0] for x in result]);steps+=sum(len(x[1]) for x in result)
  def different(i,j):return any(a!=b for a,b in zip(result[i][1],result[j][1]))
  u=bits[-1]
  strict.append([u[1]==0 and u[0] in (1,2) and u[j] in (1,2) and u[j+1]==3
     and all(different(a,b) for a,b in ((1,0),(1,j),(0,j+1),(j,j+1))) for j in range(2,16,2)])
 return np.array(bits,np.int8),steps,np.array(strict,bool)
if __name__=='__main__':
 check('training.lock')
 plans=jobs(build,read('roots.json')['mix']);dump('mix.plan',plans)
 seal('mix.seal',['training.lock','mix.plan','r1.npz','s1.npz','coverage.json'])
 put('mix.open',dict(time=time.time(),seal=sha('mix.seal')))
 out=jobs(measure,plans);dump('mix.grade',out)
 seal('mix.finish',['mix.open','mix.grade'])
 print('mixed local menus',sum(g is not None for g in out),flush=True)
