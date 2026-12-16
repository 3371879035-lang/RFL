from common413 import *
from public413 import encode
from actor413 import Actor
from zipfile import ZipFile,ZIP_DEFLATED
def make():
 path=P/'feedback413.zip'
 with ZipFile(path,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
  for dest,src in [('actor413.py',P/'actor413.py'),('public413.py',P/'public413.py'),('actor.npz',P/'fit1'/'actor.npz'),('USE.md',P/'USE.md')]:z.write(src,dest)
 import tempfile
 with tempfile.TemporaryDirectory() as d:
  with ZipFile(path) as z:z.extractall(d)
  m=Actor(Path(d)/'actor.npz');dp=next((P/'wire1'/'capture'/'0').glob('*_blind'));tr=traces(dp);ct=0;mx=0.
  for k in 'UT':
   cases=read(dp/(k+'_cases.json'))
   for b in read(dp/(k+'_blocks.json')):
    for (n,j),f in zip(b['offers'],b['forecasts']):
     r=cases[n];q,s=r['q'],r['s'];x=encode(tr[k,r['h']],r['g'],r['opts'],q,s,r['first_test']['y'][str(q)],r['second_test']['y'][str(s)])
     g,c=m.predict(*x);mx=max(mx,float(np.abs(np.stack((g[j],c[j]))-f).max()));ct+=1
  assert mx<1e-10 and ct>0
 dump(P/'bundle.json',dict(sha256=sha(path),bytes=path.stat().st_size,wire_forecasts_checked=ct,max_abs=mx));print(ct,mx)
if __name__=='__main__':make()

