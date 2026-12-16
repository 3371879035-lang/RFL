from env435 import *
from concurrent.futures import ProcessPoolExecutor
def worker(i):
 out=HOME/'experience';stats=Counter();X=[];Z=[];C=[];ids=[];keys=[];start=time.monotonic()
 with gzip.open(out/f'source_{i}.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for meta,j in cases(i,'practice',out,stats):
   row=[j.factorial(t) for t in range(16,40)];X.append(meta['x']);ids.append(meta['root']);keys.append([i,int(meta['k']=='T'),meta['w'],meta['h']]);Z.append([s[0] for s in row]);C.append([s[1] for s in row])
   # All raw terminal/edge receipts stored in npz; store the public failure and an entire physical factorial as a checkable witness per task.
   f.write(encode(dict(meta={k:v for k,v in meta.items() if k!='x'},ties=[j.raw(t) for t in (0,1)],first=j.raw(16)))+'\n')
 p=out/f'part_{i}.npz';np.savez_compressed(p,x=np.array(X,'f4'),z=np.array(Z,'u1'),c=np.array(C,'u1'),ids=np.array(ids,'i8'),keys=np.array(keys,int))
 r=dict(i=i,n=len(X),counts=stats,seconds=time.monotonic()-start,sha=digest(p));wr(out/f'exit_{i}.json',r);return r
if __name__=='__main__':
 out=HOME/'experience';out.mkdir();(out/'world').mkdir();wr(out/'start.json',dict(setup=STARTS,source=SEED,windows=W,protocol=digest(HOME/'PROTOCOL.md'),code={n:digest(HOME/n) for n in ('env435.py','collect435.py')}))
 with ProcessPoolExecutor(8) as pool:res=list(pool.map(worker,range(8)))
 wr(out/'done.json',dict(complete=True,workers=res));print([(r['i'],r['n']) for r in res],flush=True)

