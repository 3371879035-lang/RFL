from source422 import *
from public422 import process
def extract(arg):
 i,src,dest=arg;info=next(x for x in read(src/'audit.json')['workers'] if x['i']==i);file=src/f'data_{i}.npz';assert sha(file)==info['sha']
 with np.load(file) as z:
  pos={(int(w),int(k),int(rt)):a for a,(w,k,rt) in enumerate(zip(z['window'],z['track'],z['id']))};A=np.empty((len(z['id']),12,2,28),np.float32);seen=set();dig=[]
  for folder in sorted((src/'capture'/str(i)).glob('window_*')):
   _,w,k=folder.name.split('_');p=folder/'records.json';data=read(p);dig.append((folder.name,sha(p)))
   for u in data['study']:
    r=data['rows'][u];ix=pos[int(w),int(k=='T'),r['rt']];tar=targets(r);assert ix not in seen;seen.add(ix)
    for v,t in enumerate(r['paired19']):
     for j,g in enumerate(tar):
      assert token(t,g)==z['O'][ix,v,j];A[ix,v,j]=process(t,g)
  assert len(seen)==len(z['id']);f=dest/f'p_{i}.npz';np.savez_compressed(f,X=A);return dict(i=i,roots=len(seen),sha=sha(f),oldsha=info['sha'],record_hashes=dig)
if __name__=='__main__':
 tag=sys.argv[1];src={'archive':V21/'practice1','new':P22/'practice1','wire':P22/'wire_practice'}[tag];d=P22/('trace_'+tag);d.mkdir();ids=[r['i'] for r in read(src/'audit.json')['workers']]
 with ProcessPoolExecutor(len(ids)) as ex:rows=list(ex.map(extract,[(i,src,d) for i in ids]))
 dump(d/'done.json',dict(complete=True,workers=rows,source=sha(src/'audit.json'),feature_code=sha(P22/'public422.py')));print([(r['i'],r['roots']) for r in rows])
