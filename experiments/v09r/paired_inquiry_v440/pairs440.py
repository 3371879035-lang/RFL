from value440 import *
from memory439 import bucket
def worker(i):
 lib=Library();data={k:[] for k in ('id','rep','x','q','y')};uniq=0;cases=0
 for source in ('old','calread','prevtrain','prevtest','fresh','lastfield'):
  ff=(W/'history' if source=='lastfield' else OLD/'library')/f'{source}_{i}.npz'
  meta=(rd(W/'history'/'done.json')['shards'][i] if source=='lastfield' else rd(ff.with_suffix('.json')))
  assert meta['sha']==dig(ff)
  with np.load(ff) as f:arr=dict(f)
  for ix,id0 in enumerate(arr['id']):
   if source!='lastfield' and bucket(id0)<8:continue
   x=arr['x'][ix];v=int(arr['v'][ix]);prep=lib.prep(x);lab=Pairs(arr['z'][ix],arr['p'][ix]);cases+=1;cache={}
   for rep in (0,2,4,6):
    r=arr['r'][ix,rep];paid=int(arr['c'][ix,rep]);y=int(arr['y'][ix,rep]);key=(paid,y,r.tobytes())
    if key not in cache:
     p=Plan(lib.mixture(prep,r),paid,v,y);xx=shared(lib,prep,r,paid);qq=options(p);target=lab.labels(p);cache[key]=(xx,qq,target);uniq+=1
     assert np.isfinite(target).all() and np.isfinite(qq).all()
    else:xx,qq,target=cache[key]
    for k,d in zip(data,(id0,rep,xx,qq,target)):data[k].append(d)
 dst=W/'pairs'/f'block_{i}.npz';assert not dst.exists();np.savez_compressed(dst,**{k:np.asarray(v,dtype='i8' if k=='id' else 'i2' if k=='rep' else 'f4') for k,v in data.items()});z=dict(i=i,cases=cases,samples=len(data['id']),unique_visible_case_receipts=uniq,sha=dig(dst));wr(dst.with_suffix('.json'),z);return z
def main():
 out=W/'pairs';out.mkdir();wr(out/'start.json',dict(utc=time.time(),code=dig(Path(__file__)),value=dig(W/'value440.py'),protocol=dig(W/'PROTOCOL.md')))
 with ProcessPoolExecutor(8) as pool:s=list(pool.map(worker,range(8)))
 ids=np.concatenate([np.load(out/f'block_{i}.npz')['id'][::4] for i in range(8)]);hist=set(int(v) for v in ar('id')[ar('tr')]);assert not hist.intersection(ids)
 train=set(int(v) for v in ids if not dev(v));dc=set(int(v) for v in ids if dev(v));assert not train.intersection(dc)
 z=dict(utc=time.time(),samples=len(ids)*4,cases=len(ids),roots=len(train|dc),train_roots=len(train),dev_roots=len(dc),workers=s);wr(out/'done.json',z);print(enc({k:v for k,v in z.items() if k!='workers'}),flush=True)
if __name__=='__main__':main()

