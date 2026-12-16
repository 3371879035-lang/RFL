"""Frozen winner followed by one common, separately identified extra-value estimator."""
from core500 import *
sys.modules.setdefault('value500',sys.modules[__name__])
phase='final'
def stability(s):
 # Same history window as the trunk. No plant id, rate, root or future labels.
 recent=np.array([v for _,v in s.M[-K:]])
 flags=recent[:,38:40];runs=flags.prod(1)
 keys=np.all(recent[:,:38]==np.array(code(s.plan)),axis=1)
 prev=flags[keys]
 def freq(x):return np.abs(np.diff(x)).mean() if len(x)>1 else 0.
 drift=[freq(flags[:,0]),freq(flags[:,1]),freq(runs),
        runs.mean(),runs[-4:].mean()-runs.mean(),keys.mean(),
        freq(prev.prod(1)),*(prev.mean(0) if len(prev) else (0.,0.)),
        *np.mean(abs(flags-flags[-1]),0),
        np.mean(abs(recent[:,222:234]-recent[-1,222:234]))]
 return np.asarray(drift)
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
 return np.r_[z,z[:34]*h,z[:34]*float(x==q),z[:34]*dep,stability(s)]
@functools.lru_cache(None)
def coefficients(which):
 return np.load(which+'.npy')
@functools.lru_cache(1)
def adjustments():
 z=read('final.json')
 return np.array(z['cut']),np.array([b['step'] for b in z['cells']])
def predict(row,which):
 # Reference zero is C, not the option of buying later
 if which=='offer':return np.array([row[28],0.])
 w=coefficients(which)
 v=w[0]+row@w[1:]
 if which=='pilot':return v
 c=predict(row,'pilot');cut,step=adjustments()
 ab,ac=v+step[np.searchsorted(cut,c[0]-max(0.,c[1]))]
 return np.array([ac,ac-ab])
def decide(s,values):
 a,b=values
 edge=float(a-max(b,0.))
 if edge<=0 and b<0:s.right=False
 return edge
def quote(s,Q,p,d,k):
 return decide(s,predict(features(s,Q,p,d,k),phase))
def opportunity(s):
 Q=s.menu();p=s.estimate(Q,s.left)
 v=p[:,9].copy();v[p[:,2]<p[0,2]]=-np.inf;v[0]=0
 d=int(v.argmax());k=1+int(p[1:,10].argmax())
 row=features(s,Q,p,d,k);values=predict(row,phase)
 return dict(h=s.left,Q=Q,d=d,k=k,scores=p[:,10].copy(),deploy=v,x=row,values=values,price=float(values[0]-max(values[1],0.)))
def fork(c,s,w,n):
 rolls=[]
 for i in range(n):
  t=50000+i*250
  triple=[]
  # Same plant, tape index and budget; only A consumes two practices at t.
  for path_id in range(3):
   u=s.clone();u.loss=0
   if path_id==2:u.right=False
   act(c,u,w['Q'][w['k' if path_id==0 else 'd']],path_id==0,t)
   first=u.left;j=1
   while u.left:
    act(c,u,*u.choose(),t+j);j+=1
   paid=any(x[2] for x in u.log)
   carry=0
   if s.j<7:
    nxt=State(s.j+1,u.M,s.name);j=0
    while nxt.left:
     act((c[0],s.j+1,c[3]),nxt,*nxt.choose(),80000+i*250+j);j+=1
    carry=nxt.loss
   triple.append((u.loss,first,int(paid),u.left,carry))
  rolls.append(triple)
 return np.array(rolls,dtype=np.int16)
def path(r,name,kind):
 global phase
 phase=kind
 M=[];blocks=[];records=[]
 seq=list(native.schedule(r,'flow',8,train_rate(r) if kind!='final' else (.225 if r%2==0 else .4)))+[None]
 pick=random.Random(W.seed(r,'blocks')).sample(range(8),4)
 for j,z in enumerate(seq[:-1]):
  c=(r,j,z,seq[j+1]);s=State(j,M,name);t=0;options=[]
  while s.left:
   t+=1
   if s.log and s.right and s.left>=28 and len(s.menu())>1:
    w=opportunity(s)
    options.append((s.clone(),w))
    buy=decide(s,w['values'])>0
    q=w['Q'][w['k'] if buy else w['d']]
   else:q,buy=s.choose()
   act(c,s,q,buy,t)
  M=s.M
  actions=['A' if w['price']>0 else 'B' if w['values'][1]>=0 else 'C' for _,w in options]
  blocks.append(dict(log=s.log,plan=s.plan,nmem=len(M),loss=s.loss,actions=actions))
  if options:
   bought=actions[-1]=='A'
   snap,w=options[-1] if bought else random.Random(W.seed(r,j,name,'unbought')).choice(options)
   if kind=='final':
    records.append((c,snap,w))
   elif j in pick:
    records.append((j,w,fork(c,snap,w,2 if kind=='offer' else 3)))
 return dict(r=r,name=name,blocks=blocks,records=records)
def sample(arg):
 r,kind=arg
 return [path(r,name,kind) for name in ('r','s')]
def estimate(data,cal=False):
 pts=[(i,w,(roll[:,:,0]+roll[:,:,4]).mean(0)) for i,group in enumerate(data) for g in group for _,w,roll in g['records']]
 x=np.stack([w['x'] for _,w,_ in pts]);y=np.array([a[2]-a[:2] for _,_,a in pts]);fold=np.array([i%4 for i,_,_ in pts])
 if cal:
  w=coefficients('pilot')
  pred=x@w[1:]+w[0];same=x[:,0]
  assert np.allclose(pred,[z['values'] for _,z,_ in pts])
  # The two distinct advantages: B-A and C-A in losses.
  root_id=np.array([i for i,_,_ in pts])
  raw=np.column_stack((pred[:,0]-pred[:,1],pred[:,0]))
  truth=np.column_stack((y[:,0]-y[:,1],y[:,0]))
  edge=raw.min(1)
  cut=np.quantile(edge,[.2,.4,.6,.8])
  bins=np.searchsorted(cut,edge)
  # One affine shrink plus root-clustered held-out quantile corrections, not a new max.
  coef=w.copy();fits=[];ql=[]
  for j in range(2):
   X=np.stack([np.ones(len(y)),raw[:,j],same],1)
   reg=np.diag([0.,1.,20.])
   a,b,d=np.linalg.solve(X.T@X+reg,X.T@truth[:,j]+reg[:,1])
   col=w[:,0]-w[:,1] if j==0 else w[:,0]
   coef[:,j]=b*col;coef[0,j]+=a;coef[1,j]+=d
   fits.append([a,b,d])
  resid=truth-x@coef[1:]-coef[0]
  for k in range(5):
   ix=bins==k
   e=resid[ix];mu=e.mean(0)
   ids=np.unique(root_id[ix]);n=len(ids)
   sums=np.array([(e[root_id[ix]==i]-mu).sum(0) for i in ids])
   se=np.sqrt(n/(n-1)*(sums**2).sum(0))/len(e)
   step=mu*n/(n+len(data)/5)-se
   ql.append(dict(n=len(e),streams=n,raw=raw[ix].mean(0),truth=truth[ix].mean(0),resid=mu,se=se,step=step))
  # Largest nondecreasing vector bounded above by each original
  # conservative bin mean. Never bid up a low bin after observing noise.
  bound=np.array([v['truth']-v['resid']+v['step'] for v in ql])
  floor=np.minimum.accumulate(bound[::-1],axis=0)[::-1]
  for cell,b,h in zip(ql,bound,floor):
   cell['original']=b;cell['monotone']=h;cell['step']=cell['step']+h-b
  return coef,dict(n=len(y),fit=fits,cut=cut,cells=ql,mean=y.mean(0),before=pred.mean(0))
 def fit(mask,penalty):
  m=x[mask].mean(0);scale=x[mask].std(0).clip(.02)
  u=(x[mask]-m)/scale
  v=np.linalg.solve(u.T@u+np.eye(x.shape[1])*penalty,u.T@y[mask])/scale[:,None]
  return np.vstack([y[mask].mean(0)-m@v,v])
 errors={}
 for a in (10,100,1000,10000):
  p=np.zeros_like(y)
  for f in range(4):
   w=fit(fold!=f,a);p[fold==f]=w[0]+x[fold==f]@w[1:]
  errors[str(a)]=np.mean((y-p)**2)
 best=min(errors,key=errors.get)
 return fit(fold>=0,int(best)),dict(n=len(y),mean=y.mean(0),errors=errors,penalty=best)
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
