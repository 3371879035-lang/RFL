"""Independent post-selection training; no development panels are consumed."""
from loop490 import *
def sample(r):
 c=context(r);o=incumbent(c);v=roll(c,0,o,receipt=True)
 records=[];table={};extra=[];steps=v['n']
 # Both training algorithms receive the union of the paired action contrasts.
 for role in roles[:2]:
  s=start(v,o,role,blank(),None);ingest(s,0,encode(v,v,o))
  for t in range(5):
   d=choose(s,H);net=s['net']
   g=d['switch']
   if g:
    old,best,x,_,_=g
    for i in (old,best):
     q=s['qs'][i];table.setdefault(q,len(table))
    records.append([role,t,table[s['qs'][old]],table[s['qs'][best]],x])
   if t==4:break
   i=d['best']
   if t==0 and len(s['qs'])>1 and r%3:
    priority=-(d['adj']+(1-d['adj'])*net['support']*net['repair']) if hazard(v) else d['risk']
    i=1+int(priority[1:].argmin())
   q=s['qs'][i];z=roll(c,11+t,q,receipt=True);steps+=z['n']
   obs=encode(v,z,q);obs['hit']=int(divergence(z,[o])[0][0]>=0)
   diagnostic(s,i,z,obs)
   raw=candidates(z,q) if not z['y'][2] and q[-1]<0 else {}
   if q[6]>=0 and raw and len(pressure(z)) and not extra:
    kind=threat(z,int(pressure(z)[-1]));dt=class_at(z,kind)
    pool=[b for b,k in raw.items() if 0<=k[0]<dt]
    if pool:
     rng=random.Random(seed(r,'exec'));pool=rng.sample(pool,min(len(pool),24))
     X=[future_x(z,b,raw[b][0],dt,kind) for b in pool]
     labels=[]
     for k in range(8):
      parent=roll(c,201+k,q,receipt=True);steps+=parent['n'];time0=class_at(parent,kind)
      labels.append([time0,*[p for p,a in divergence(parent,pool)]])
     extra=[X,labels]
   ingest(s,i,obs,(z,raw) if raw else ())
   if not obs.get('censored'):s['ref']=i
 grade=[[[w['n'],w['y'][2]] for w in [roll(c,k,q) for k in range(311,319)]] for q in table]
 return dict(r=r,steps=steps,examples=records,grades=grade,actions=list(table),future=extra)
def fit(data):
 X=[];Y=[];n=[];U=[];V=[]
 for index,d in enumerate(data):
  for role,t,i,j,x in d['examples']:
   a,b=np.array(d['grades'])[[i,j],:,1]
   X.append(x);Y.append(np.mean(b-a));n.append(index)
  if d['future'] and index<480:
   examples,labels=d['future']
   for dt,*frames in labels:
    for x,t in zip(examples,frames):U.append(x);V.append([dt>=0,0<=t<dt])
 x=np.array(X);y=np.array(Y);i=np.array(n)<480
 # Paired difference fit; root-level separated out-of-sample recalibration.
 coef=np.linalg.solve(x[i].T@x[i]+np.eye(x.shape[1])*4,x[i].T@y[i])
 z=np.c_[np.ones(sum(~i)),x[~i]@coef]
 price=np.linalg.solve(z.T@z+np.diag([2.,.5]),z.T@y[~i]+[0.,.5])
 u=np.array(U);v=np.array(V,dtype=float);timing=[]
 for k in (0,1):
  mask=np.ones(len(v),bool) if not k else v[:,0]>0
  X=u[mask];Y=v[mask,k];w=np.zeros(X.shape[1])
  for _ in range(16):
   p=sig(X@w);w-=np.linalg.solve((X.T*(p*(1-p)))@X+np.eye(len(w))*32,X.T@(p-Y)+32*w)
  timing.append(w.tolist())
 return dict(coef=coef.tolist(),price=price.tolist(),timing=timing,n=int(len(y)),won=int(sum(x[:,1])),timing_labels=len(u))
if __name__=='__main__':
 assert not (D/'selected.json').exists()
 with ProcessPoolExecutor(11) as pool:data=list(pool.map(sample,roots('switch')))
 put('chosen_examples.json',data);z=fit(data);put('selected.json',z);print(z['n'],z['won'],z['timing_labels'],z['price'])