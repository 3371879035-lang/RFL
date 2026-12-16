import probe471 as a
import world471 as w
import split471 as old
from collections import Counter
def one(x):
 w.make=old.w.make;w.base=old.w.base;c=w.context(x['root']);f=x['f'];p=tuple(f['pre']['p']);b=w.base(c);rec=[]
 for i,pr in enumerate(f['pairs']):
  if not w.repair(*pr):continue
  q=(*a.centers(pr[1])[0],24)
  for j in range(4):
   t=4000+4*i+j;o,d,u,m=[w.roll(c,t,pg,receipt=pg in (b,p)) for pg in (b,p,(b[0],*q),(p[0],*q))]
   if not w.repair(o,d):continue
   h=o['when'][0];site=o['ev'][0];rec.append(dict(h=h,start=w.site_dist(site,o['path'][0]),o=o['n'],m=m['n'],pre=0<=m['routehit']<h,both=m['y'][2],u=u['y'][2],bypass=site not in m['path'] and site not in u['path'],taboo=q[:2],fault=site))
 return rec
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(max_workers=8) as ex:data=sum(ex.map(one,old.w.read('dev1.json')),[])
 w.put('bottleneck.json',data);import numpy as np
 for key in ('pre','both','u','bypass'):print(key,sum(z[key] for z in data))
 print('cross',Counter((z['pre'],z['both'],z['bypass']) for z in data));print('median',*[np.median([z[key] for z in data]) for key in ('h','start','o','m')])

