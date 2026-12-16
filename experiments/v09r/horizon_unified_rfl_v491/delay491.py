from loop491 import *
from delaymodel491 import label,predictors
from scipy.optimize import minimize
def sample(r):
 c=context(r);o=incumbent(c);v=roll(c,0,o,receipt=True)
 rng=random.Random(seed(r,'mechanism'))
 ret=dict(r=r,rows=[],steps=v['n'])
 for role in roles[:2]:
  s=start(v,o,role,blank(),None);ingest(s,0,encode(v,v,o))
  if len(s['qs'])<2:continue
  d=choose(s,H);w=d['adj']+(1-d['adj'])*s['net']['support']*s['net']['repair']
  a=s['qs'][1+int(np.argmax(w[1:]))];z=roll(c,11,a,receipt=True);ret['steps']+=z['n']
  p=pressure(z)
  if z['y'][2] or not len(p):continue
  k=threat(z,int(p[-1]));dt=class_at(z,k)
  raw=candidates(z,a);pool=[q for q,di in raw.items() if 0<=di[0]<dt]
  for q in rng.sample(pool,min(16,len(pool))):
   cases=[]
   for tape in range(301,307):
    y=roll(c,tape,q,receipt=True);ret['steps']+=y['n']
    first=divergence(y,[a])[0][0];t=class_at(y,k)
    cases.append([first,dt,t,y['n'],y['y'][2],label(first,dt,t,y['n'],y['y'][2])])
   ret['rows'].append([role,q,predictors(z,q,raw[q][0],dt,k),cases])
 return ret
def fit(data):
 rows=[(x,np.bincount([a[-1] for a in cases],minlength=4),i) for i,r in enumerate(data) for _,_,x,cases in r['rows']]
 x,y,g=map(np.asarray,zip(*rows));train=g<384
 u=x[train];v=y[train]
 def fn(w):
  b=w.reshape(4,-1);z=u@b.T;z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
  return float(-(v*np.log(p)).sum()+8*w@w),((6*p-v).T@u).ravel()+16*w
 ans=minimize(fn,np.zeros(4*x.shape[1]),jac=True,method='L-BFGS-B',options=dict(ftol=1e-12))
 assert ans.success
 b=ans.x.reshape(4,-1);t=x[~train]@b.T;p=np.exp(t);p/=p.sum(1,keepdims=True);v0=y[~train];f=v.sum(0)/v.sum()
 score=lambda p:float((v0*(1-2*p)+6*p*p).sum()/v0.sum())
 return dict(coef=b.tolist(),counts=v.sum(0).tolist(),validation=v0.sum(0).tolist(),brier=score(p),reference=score(f))
if __name__=='__main__':
 with ProcessPoolExecutor(11) as pool:data=list(pool.map(sample,roots('delay')))
 put('delay_data.json',data);z=fit(data);put('delay.json',z);print(z['counts'],z['validation'],z['brier'],z['reference'])
