"""Competing outcomes: untested / monitored clearance / delayed recurrence / persistent or censored."""
from world490 import *
def label(first,dt,t,n,escaped):
 if not 0<=first<dt:return 0
 if t<0 and (escaped or n>dt+8):return 1
 if t>dt:return 2
 return 3
def predictors(z,b,t,dt,kind):
 f=z['spatial'][t];d=b[9]
 return list(map(float,[1,*kind,t/256,(dt-t)/256,dt/256,z['n']/256,(dt-t<8),f[5],f[21],min(f[22],12)/12,
  sum(f[13:21]>=3)/8,d<8,16<=d<28,d>=28,len(b)>10,site_dist(z['path'][t],z['path'][dt])/64,
  site_dist(z['path'][dt],z['path'][-1])/64,site_dist(z['path'][t],b[7:9])/64]))
@functools.lru_cache(None)
def weights():return np.asarray(read('delay.json')['coef']) if (D/'delay.json').exists() else None
def forecast(x):
 a=weights()@x;v=np.exp(a-a.max());return (v/v.sum()).tolist()
