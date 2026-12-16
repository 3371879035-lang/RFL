"""Independent, paired post-selection pricing before VOI data collection."""
from loop490 import *
def sample(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True)
 ss=[start(v,q,role,blank(),None) for role in roles[:2]]
 rows=[];cache={}
 for s in ss:ingest(s,0,encode(v,v,q))
 for stage in (0,1):
  for h,s in enumerate(ss):
   d=choose(s,H);net=s['net']
   if h==stage==0:
    score=-(d['adj']+(1-d['adj'])*net['support']*net['repair']) if hazard(v) else d['risk']
    i=1+int(score[1:].argmin()) if len(score)>1 else 0
   order=d['risk'].argsort().tolist()
   comb=[j for j in order if s['qs'][j][9]>=0]
   for j in dict.fromkeys(order[:4]+comb[:1]+([i] if stage==0 else [])):
    ref=s['parent'][j] if j in s['learned'] else s['ref']
    raw=s['learned'][j][2:] if j in s['learned'] else net['trans'][j]
    a,b=s['qs'][ref],s['qs'][j]
    for k in (a,b):cache.setdefault(k,len(cache))
    rows.append([h,stage,cache[a],cache[b],*map(float,raw),float(net['prob'][j,0]),float(s['M'][-1]['summary'][0])])
  if not stage:
   qa=ss[0]['qs'][i];z=roll(c,11,qa,receipt=True);ext=candidates(z,qa) if i and not z['y'][2] else {}
   for s in ss:
    assert s['qs'][i]==qa
    obs=encode(v,z,qa);obs['hit']=int(divergence(z,[q])[0][0]>=0)
    s['ref']=i;ingest(s,i,obs,(z,ext))
 grade=[[[w['n'],*w['y']] for w in [roll(c,t,k) for t in range(301,309)]] for k in cache]
 return [r,v['n']+z['n'],rows,grade]
def fit(data):
 ans={}
 for h,role in enumerate(roles[:2]):
  design=[[],[],[]]
  for r,_,rows,Y in data:
   for arm,t,i,j,up,dn,b,prev in rows:
    if arm!=h:continue
    for a,z in zip(Y[i],Y[j]):
     if i!=j:design[a[3]].append([dn if a[3] else up,int(a[3]!=z[3]),t])
     design[2].append([b,z[1],prev])
  out=[]
  for rows in design:
   p,y,b=np.array(rows).T;p=p.clip(.0001,.9999)
   x=np.c_[np.ones(len(y)),np.log(p/(1-p)),b];prior=np.array([0.,1.,0.]);u=prior.copy()
   for _ in range(16):
    z=sig(x@u);u-=np.linalg.solve((x.T*(z*(1-z)))@x+np.eye(3)*40,x.T@(z-y)+40*(u-prior))
   out.append(u.tolist())
  ans[role]=out
 return ans
if __name__=='__main__':
 assert not (D/'rh.json').exists()
 with ProcessPoolExecutor(11) as ex:data=list(ex.map(sample,roots('reprice')))
 put('rh_examples.json',data);put('rh.json',fit(data));print(fit(data))
