from pathlib import Path
import os,sys,gzip,json,time
P30=Path(__file__).resolve().parent
sys.setrecursionlimit(max(3000,sys.getrecursionlimit()))
sys.path.insert(0,str(P30.parent/'practice_opportunity_v429'))
from selector429 import *
from feature430 import F,one,all_reads,tracepair

def extract(arg):
 name,i=arg;src=(P25 if name=='R' else P23)/'practice1';p=src/f'data_{i}.npz';ap=(P29/'practice'/f'rehearse_{i}.npz' if name=='R' else P27/'fit'/f'cal_{i}.npz')
 with np.load(p) as df:z={k:df[k] for k in ('id','track','window','first','Y','root','px','stats','receipt','inc')}
 with np.load(ap) as f:ids,goal,Z=(f[n] for n in ('ids','goal','Z'))
 assert np.array_equal(ids,z['id']);E=embed(loadall()[0],z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);mid=np.empty((len(ids),8,2,F),np.uint8);ix=0;cnt=Counter()
 for fd in sorted((src/'capture'/str(i)).glob('window_*')):
  _,wi,k=fd.name.split('_');rr=read(fd/'records.json');raw={}
  with gzip.open(fd/'chronology.jsonl.gz','rb') as inp:
   for line in inp:
    if b'"label19"' not in line[:96]:continue
    _,wave,a=json.loads(line)
    if a[1]=='label19' and a[2] in ('episode','edit','whole') and 24<=a[5]<32:raw[wave,a[3]]=a
  for u in rr['study']:
   r=rr['rows'][u];wave=int(u.split(':')[0]);ts=targets(r);s=int(z['first'][ix]);assert int(r['rt'])==ids[ix] and int(k=='T')==z['track'][ix] and int(wi)==z['window'][ix]
   for it,(bs,_,tsids) in enumerate(r['future19'][:8]):
    rb=raw[wave,bs];bt,bsub=tracepair(rb)
    for j,idx in enumerate((s,1-s)):
     rz=raw[wave,tsids[str(ts[idx])]];vt,vsub=tracepair(rz);cd=int(Z[ix,it,j]);end=rz[11 if rz[2]=='edit' else 9];assert (cd%16//4,cd%4,cd//16-2)==(rb[8],end,z['Y'][ix,it,idx]);reads=all_reads(bt,bsub,vt,vsub);mid[ix,it,j]=reads;cnt.update(queries=1,available=int((reads!=3).sum()))
   ix+=1
 assert ix==len(ids);f=P30/'practice'/f'{name}_{i}.npz';np.savez_compressed(f,ids=ids,goal=goal,E=E.astype('float32'),Z=Z[:,:8].astype('int16'),K=klabel((Z[:,8:,:].astype('int16')//16-2).mean(1)).astype('int8'),M=mid)
 return dict(i=i,group=name,cases=ix,sha=sha(f),source=sha(p),endpoints=sha(ap),**cnt)
if __name__=='__main__':
 o=P30/'practice';o.mkdir();t=time.monotonic()
 with ProcessPoolExecutor(8) as ex:rs=list(ex.map(extract,[(s,i) for s in ('R','C') for i in range(8)]))
 ids={n:np.unique(np.concatenate([np.load(o/f'{n}_{i}.npz')['ids'] for i in range(8)])) for n in ('R','C')};assert not np.intersect1d(ids['R'],ids['C']).size;np.savez_compressed(o/'ids.npz',R=ids['R'],C=ids['C']);dump(o/'done.json',dict(complete=True,workers=rs,counts={k:len(v) for k,v in ids.items()},seconds=time.monotonic()-t,code=sha(P30/'source430.py'),statistic=sha(P30/'feature430.py')));print({k:len(v) for k,v in ids.items()})
