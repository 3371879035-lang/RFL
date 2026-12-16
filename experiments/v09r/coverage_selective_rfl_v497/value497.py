"""Frozen winner followed by one common, separately identified extra-value estimator."""
from core497 import *
sys.modules.setdefault('value497',sys.modules[__name__])
phase='final'
def features(s,Q,p,d,k):
 v=s.last;bit=v['bit'];x=Q[d];q=Q[k]
 a=np.array(replay(x,v));b=np.array(replay(q,v));last=np.array(v['submitted'])
 diff=np.nonzero(a!=b)[0]
 probs=prob(p[:,2]);inc=probs[0];dep=probs[d];bid=probs[k]
 h=s.left/84
 z=[float(x==q),not len(diff),len(diff)/14,(diff[0] if len(diff) else 14)/14,np.sum(last!=b)/14,
    np.sum(last!=a)/14,np.sum(b-a)/42,len(q)/2,len(x)/2,int(d==0),*s.stats(x),*s.stats(q),
    len(Q)/16,h,len(s.log)/6,*eye4[bit],len(v['hits'])/14,
    inc,dep,bid,dep-bid,dep-inc,dep*2-bid-inc,p[k,10],np.mean(p[1:,10]),np.std(p[1:,10]),p[d,9],p[k,9],probs.std(),
    *prob(p[k,:2]),*prob(p[d,:2]),*prob(p[k,3:5]),*prob(p[d,3:5]),
    *dynamics(v)]
 # Interaction terms condition the single regressor, no second max or fee threshold.
 z=np.array(z,dtype=float)
 return np.r_[z,z[:34]*h,z[:34]*float(x==q),z[:34]*dep]
@functools.lru_cache(None)
def coefficients(which):
 return np.load(which+'.npy')
def predict(row,which):
 if which=='offer':return float(row[28])
 w=coefficients(which)
 return float(w[0]+w[1:]@row)
def quote(s,Q,p,d,k):
 return predict(features(s,Q,p,d,k),phase)
def opportunity(s):
 Q=s.menu();p=s.estimate(Q,s.left)
 v=p[:,9].copy();v[p[:,2]<p[0,2]]=-np.inf;v[0]=0
 d=int(v.argmax());k=1+int(p[1:,10].argmax())
 row=features(s,Q,p,d,k)
 return dict(h=s.left,Q=Q,d=d,k=k,scores=p[:,10].copy(),deploy=v,x=row,price=predict(row,phase))
def fork(c,s,w,n):
 # Both choices receive their real experience through act. No reset of evidence or rights.
 rolls=[]
 for i in range(n):
  t=50000+i*250
  pair=[]
  for paid,key in enumerate(('d','k')):
   clone=s.clone();clone.loss=0
   act(c,clone,w['Q'][w[key]],bool(paid),t)
   assert clone.right==bool(not paid)
   first=clone.left
   j=1
   while clone.left:
    act(c,clone,*clone.choose(),t+j);j+=1
   pair.append((clone.loss,first,int(not clone.right),clone.left))
  rolls.append(pair)
 return np.array(rolls,dtype=np.int16)
def path(r,name,kind):
 global phase
 phase=kind
 M=[];blocks=[];records=[]
 for j,z in enumerate(native.schedule(r,'flow',8,.225 if r%2==0 else .4)):
  c=(r,j,z);s=State(j,M,name);t=0;options=[]
  while s.left:
   t+=1
   if s.log and s.right and s.left>=28 and len(s.menu())>1:
    w=opportunity(s)
    options.append((s.clone(),w))
    buy=w['price']>0
    q=w['Q'][w['k'] if buy else w['d']]
   else:q,buy=s.choose()
   act(c,s,q,buy,t)
  M=s.M
  blocks.append(dict(log=s.log,plan=s.plan,nmem=len(M),loss=s.loss))
  if options:
   snap,w=options[-1] if not s.right else random.Random(W.seed(r,j,name,'unbought')).choice(options)
   if kind=='final':
    if not s.right:records.append((c,snap,w))
   else:
    records.append((j,w,fork(c,snap,w,2 if kind=='offer' else 3)))
 return dict(r=r,name=name,blocks=blocks,records=records)
def sample(arg):
 r,kind=arg
 return [path(r,name,kind) for name in ('r','s')]
def estimate(data,cal=False):
 pts=[(i,w,y) for i,group in enumerate(data) for g in group for _,w,y in g['records']]
 x=np.stack([w['x'] for _,w,_ in pts]);y=np.array([np.mean(y[:,0,0]-y[:,1,0]) for _,_,y in pts]);fold=np.array([i%4 for i,_,_ in pts])
 if cal:
  # Held-out on-policy recenter and shrink within same/different strata. Fold down to a single head.
  w=coefficients('pilot')
  pred=x@w[1:]+w[0];same=x[:,0]
  assert np.allclose(pred,[z['price'] for _,z,_ in pts])
  design=np.stack([np.ones(len(y)),pred,same],1)
  reg=np.diag([0.,1.,20.])
  a,b,d=np.linalg.solve(design.T@design+reg,design.T@y+reg@np.array([0.,1.,0.]))
  coef=b*w.copy();coef[0]+=a;coef[1]+=d
  return coef,dict(n=len(y),fit=[a,b,d],mean=y.mean(),before=pred.mean())
 def fit(mask,penalty):
  m=x[mask].mean(0);scale=x[mask].std(0).clip(.02)
  u=(x[mask]-m)/scale
  v=np.linalg.solve(u.T@u+np.eye(x.shape[1])*penalty,u.T@y[mask])/scale
  return np.r_[y[mask].mean()-m@v,v]
 errors={}
 for a in (10,100,1000,10000):
  p=np.zeros(len(y))
  for f in range(4):
   w=fit(fold!=f,a);p[fold==f]=w[0]+x[fold==f]@w[1:]
  errors[str(a)]=np.mean((y-p)**2)
 best=min(errors,key=errors.get)
 return fit(fold>=0,int(best)),dict(n=len(y),mean=y.mean(),errors=errors,penalty=best)
if __name__=='__main__':
 check('value.lock')
 for key,which,nm in [('value_fit','offer','pilot'),('value_cal','pilot','final')]:
  rows=jobs(sample,[(r,which) for r in read('roots.json')[key]])
  dump(which+'.pkl',rows)
  w,report=estimate(rows,nm=='final')
  put(nm+'.json',report)
  assert not Path(nm+'.npy').exists()
  np.save(nm+'.npy',w)
  print(nm,report,flush=True)
