"""Precommit the challenger before pricing it; timing from completed public parent episodes only."""
from world491 import *
@functools.lru_cache(None)
def model():
 if not (D/'selected.json').exists():return None
 return {k:np.array(v) for k,v in read('selected.json').items()}
def future_x(z,q,t,d,kind):
 f=z['spatial'][t]
 return list(map(float,[1,*kind,d/256,z['n']/256,len(np.unique(z['spatial'][:,:2],axis=0))/256,
  t/256,(d-t)/256,(d-t<8),f[21],min(f[22],12)/12,sum(f[13:21]>=3)/8,
  q[9]<8,16<=q[9]<28,q[9]>=28,len(q)>10,site_dist(z['path'][t],q[7:9])/64]))
def timing(x):
 return (1/(1+np.exp(-np.clip(model()['timing']@x,-35,35)))).tolist()
def screen_winner(s,p,risk,dur):
 i=s['ref'];j=int(risk.argmin())
 if i==j or not s['z'][i,0] or risk[i]>=2:return None
 net=s['net'];latest=next(u for u in reversed(s['M']) if not u.get('censored'))
 a,b=p[[i,j]];l=latest['summary'];win=l[2];gap=b-a;raw=net['trans'][j]
 if j in s['learned']:raw=s['learned'][j][2:]
 r=(1-a)*raw[0];h=a*raw[1]
 x=list(map(float,[1,win,l[0],l[1],l[3],a,b,gap,win*gap,r,h,r-h,
  np.log1p(len(p)),min(3,(risk[i]-risk[j])*256),dur[i]/256,dur[j]/256,
  s['qs'][j][9]>=0,s['qs'][i][9]>=0,net['support'][j],net['repair'][j],
  np.log1p(s['z'][i,0]),np.log1p(s['z'][j,0]),s['z'][j,1]/max(1,s['z'][j,0]),
  int(s['sign'][j] in s['m']['tab']),int(s['sign'][i] in s['m']['tab']),
  int(j in s['learned']),int(s['parent'].get(j)==i),float(s['inherited'][j]),a*b,win*b,win*a]))
 if model() is None:return [i,j,x,None,True]
 intercept,slope=model()['price'];value=float(intercept+slope*(model()['coef']@x))
 if value<=0:
  # Do not fall through to unpriced lower-ranked candidates.
  less=risk<=risk[i];less[i]=False
  risk[less]=np.nextafter(risk[i],np.inf)
 return [i,j,x,value,value>0]