"""Expected additional strict successes, using held-out training tapes.
P(Yc and no member of S succeeds) = P(Yc)*P(S misses | Yc).
No counterfactual simulator use during retrieval.
"""
from core500 import *
from coverage500 import signature,legacy,greedy as coarse
from ceiling500 import assess

def cell(u,S):
 # Largest overlap and UNION of previously addressed pressure cells.
 group=max(legacy(u,s) for s in S)
 union=0
 for s in S:union|=s[4]
 hit=union&u[4]
 return ((len(S)-1)//2)*30+group*3+(2 if hit==u[4] else int(bool(hit)))

def greedy(scores,v,pool,table):
 sig=[signature(v,q[1]) for q in pool]
 p=prob(scores.astype(float))*table['scale']
 out=[];S=[]
 for _ in range(7):
  marginal=p if not S else p*np.array([table['survival'][cell(x,S)] for x in sig])
  j=int(np.argmax(marginal));out.append(j);S.append(sig[j]);p[j]=-1
 assert len(set(out))==7
 return out
def build(r):
 z=native.schedule(r,'flow',1)[0];ctx=task(r,0,11,z);o=play(ctx)
 g=dict(r=r,z=z,o=o)
 if o['bit']!=0:return g
 s=State(0,[],'r1' if r%2==0 else 's1');s.observe((),o,False)
 Q=[(a,) for a in active(o)]
 a=Q[int(s.estimate(Q,s.left)[:,11].argmax())]
 v=play(ctx,a);s.observe(a,v,False);g.update(a=a,v=v)
 if v['bit'] not in (1,2) or v['executed']==o['executed']:return g
 pool=[a+(b,) for b in active(v)];w=s.estimate(pool,s.left)[:,11]
 rng=np.random.default_rng(r)
 # Prefixes are all fixed before assessing the common tapes.
 seq=[np.argsort(-w,kind='stable')[:6].tolist(),coarse(w,v,pool,read('coverage.json')['table'])[:6]]
 for _ in range(6):
  seq.append(np.argsort(-(w+rng.gumbel(size=len(w))),kind='stable')[:6].tolist())
 g.update(pool=pool,w=w,seq=seq)
 return g
def grade(g):
 if 'pool' not in g:return None
 h=dict(r=g['r'],z=g['z'],o=g['o'],repairs=[(g['a'][0],g['v'],[x[1] for x in g['pool']])])
 return [f['wins'].get(0,[]) for f in assess(h)]
def fit(rows,ys):
 cnt=np.zeros((90,2),dtype=float);hits=mass=0
 for g,tapes in zip(rows,ys,strict=True):
  if tapes is None:continue
  mass+=len(tapes)*prob(g['w'].astype(float)).sum()
  if not any(tapes):continue
  sig=[signature(g['v'],q[1]) for q in g['pool']]
  for H in tapes:
   if not H:continue
   hits+=len(H)
   for c in H:
    for seq in g['seq']:
     S=[];free=True
     for i in seq:
      if i==c:break
      S.append(sig[i]);free=free and i not in H
      cnt[cell(sig[c],S),int(free)]+=1/len(g['seq'])
 # Pool the same signature across set sizes to regularize sparse cells.
 pooled=cnt.reshape(3,30,2).sum(0)
 parent=(pooled[:,1]+.5)/(1+pooled.sum(1))
 ratio=(cnt[:,1]+np.tile(parent,3))/(cnt.sum(1)+1)
 return dict(counts=cnt,scale=min(1.,hits/mass),hits=hits,mass=mass,survival=ratio)
if __name__=='__main__':
 check('training.lock')
 rows=jobs(build,read('roots.json')['marginal']);dump('marginal.plan',rows)
 seal('marginal.seal',['training.lock','marginal.plan','r1.npz','s1.npz','coverage.json'])
 put('marginal.open',dict(time=time.time(),seal=sha('marginal.seal')))
 ys=jobs(grade,rows);dump('marginal.grade',ys)
 table=fit(rows,ys);put('marginal.json',table)
 seal('marginal.finish',['marginal.open','marginal.grade','marginal.json'])
 print('marginal',sum(t is not None for t in ys),sum(bool(t and any(t)) for t in ys),table['hits'])
