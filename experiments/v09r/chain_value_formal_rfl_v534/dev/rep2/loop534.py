"""Frozen k1 behaviour, root-cross-fitted one-step policy improvement, then independent valuation."""
from core534 import *
from ceiling534 import Graph,single
from post534 import fit
from switch534 import design

def propose(h):
 Q=h['Q'];o=h['o'];r=h['r']
 s=State(0,[],None);s.observe((),o,False)
 prior=[]
 for a in 'rsd':
  s.name=a+'1';prior.append(s.estimate(Q,s.left)[:,11])
 prior=np.array(prior)
 order=np.argsort(-prior,kind='stable')[:,:2].T.flatten().tolist()
 seq=np.random.default_rng(r).permutation(len(Q)).tolist()
 ids=list(dict.fromkeys(order+seq))[:8]
 assert len(ids)==8
 sp=task(r,0,11,native.schedule(r,'flow',1)[0])
 receipts=[play(sp,Q[i]) for i in ids]
 menus=[];out=[]
 for a in 'rsd':
  qq=[];oo=[]
  for i,v in zip(ids,receipts):
   q=Q[i]
   # Same observation and query structure as the ensemble at deployment.
   z=s.clone();z.name=None;z.observe(q,v,False);z.name=a+'1'
   pool=[q+(b,) for b in active(v)]
   sel=retrieve(z,pool)
   menu=[q,()]+[u for j in sel for u in (pool[j][1:],pool[j])]
   assert len(menu)==16
   qq.append(menu);oo.append(z.estimate(menu,z.left))
  menus.append(qq);out.append(oo)
 return dict(r=r,prior=prior,ids=ids,v=receipts,Q=menus,logits=np.array(out))

def grades(item):
 row,pick=item
 r=row['r'];law=native.schedule(r,'flow',1)[0]
 if pick is None:
  t0=901;sets=row['Q']
 else:
  t0=801;sets=[[[q[j]] for q,j in zip(lst,p)] for lst,p in zip(row['Q'],pick)]
 bits=[];cost=0
 for t in range(t0,t0+32):
  graph=Graph(task(r,0,t,law))
  vals=[single(graph,q) for s in sets for menu in s for q in menu]
  bits.append([x[0] for x in vals]);cost+=sum(len(x[1]) for x in vals)
 return np.asarray(bits,np.uint8).reshape(32,3,8,-1),cost

def features(row):
 p=prob(row['logits'].astype(float))
 return np.array([[design(z,v['bit']) for z,v in zip(M,row['v'])] for M in p])
def prepare(train):
 h=jobs(propose,[z for z in train if 'Q' in z]);dump('L.plan',h)
 seal('L.seal',['L.plan','lockScope.json','S.pool'])
 put('L.open',dict(time=time.time(),seal=sha('L.seal')))
 y=jobs(grades,[(z,None) for z in h]);dump('L.fit',y)
 # Anchor at A. First seven features model menu-relative rescue, last
 # seven carry menu mean relative to A, for absolute acceptance.
 X=[]
 for z in h:
  p=prob(z['logits'].astype(float));c=features(z)
  b=np.array([[(t[1:]-t[0]).mean(0)[[5,6,7,8,0,1,2]] for t in M] for M in p])
  X.append(np.concatenate([c,np.broadcast_to(b[:,:,None,:],c.shape)],-1))
 X=np.array(X);Y=np.array([(u==3).mean(0) for u,_ in y])
 T=Y[:,:,:,1:]-Y[:,:,:,:1]
 ix=np.array([z['r']%4 for z in h]);beta=[];D=np.empty_like(T)
 for k in range(4):
  w=np.array([fit(X[ix!=k,a].reshape(-1,14),T[ix!=k,a].flatten()) for a in range(3)])
  beta.append(w)
  D[ix==k]=np.einsum('nacqj,aj->nacq',X[ix==k],w[:,1:])+w[:,0][None,:,None,None]
 picks=np.concatenate([np.zeros_like(D[:,:,:,:1]),D],-1).argmax(-1)
 dump('L.decisions',(np.array(beta),D,picks))
 return h,picks

def evaluate(rows,picks):
 y=jobs(grades,list(zip(rows,picks)))
 dump('L.final',y)
 dump('L.data',[(z['ids'],(u[:,:,:,0]==3).mean(0).astype('f')) for z,(u,_) in zip(rows,y)])
