from pathlib import Path
import sys
P31=Path(__file__).resolve().parent
sys.setrecursionlimit(max(3000,sys.getrecursionlimit()));sys.path.insert(0,str(P31.parent/'prospective_process_probe_v430'))
from reader430 import *
PD=P31.parent/'disagreement_inquiry_v421'
def world431(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=901143100000,blind=902143100000);cfg['seed']=43136017;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i)
 return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def extract(i):
 src=PD/'practice1';f=src/f'data_{i}.npz';aud=read(src/'audit.json');assert sha(f)==next(w['sha'] for w in aud['workers'] if w['i']==i)
 with np.load(f) as a:z={k:a[k] for k in ('id','first','window','track','Y')}
 n=len(z['id']);Z=np.empty((n,8,2),np.int16);mid=np.empty((n,8,2,24),np.uint8);goal=np.empty(n,np.uint8);ix=0
 for fd in sorted((src/'capture'/str(i)).glob('window_*')):
  _,wi,k=fd.name.split('_');rr=read(fd/'records.json');raw={}
  with gzip.open(fd/'chronology.jsonl.gz','rb') as inp:
   for line in inp:
    if b'"label19"' not in line[:96]:continue
    _,wave,a=json.loads(line)
    if a[1]=='label19' and a[2] in ('episode','ref','edit','whole') and 24<=a[5]<32:raw[wave,a[3]]=a
  for u in rr['study']:
   r=rr['rows'][u];wave=int(u.split(':')[0]);ts=targets(r);s=int(z['first'][ix]);g=r['g'];assert int(r['rt'])==z['id'][ix] and int(k=='T')==z['track'][ix] and int(wi)==z['window'][ix];goal[ix]=g
   for it,(bs,rs,tsids) in enumerate(r['future19'][:8]):
    rb=raw[wave,bs];bt,bsub=tracepair(rb);ref=raw[wave,rs][6][7]
    for q,pos in enumerate((s,1-s)):
     rz=raw[wave,tsids[str(ts[pos])]];vt,vs=tracepair(rz);end=rz[11 if rz[2]=='edit' else 9];net=uc(end,ref,g)-uc(rb[8],ref,g);assert net==z['Y'][ix,it,pos];Z[ix,it,q]=paircode(rb[8],end,net);mid[ix,it,q]=all_reads(bt,bsub,vt,vs)
   ix+=1
 assert ix==n;out=P31/'practice'/f'D_{i}.npz';np.savez_compressed(out,ids=z['id'],Z=Z,M=mid,goal=goal);return dict(i=i,n=n,sha=sha(out),source=sha(f))
if __name__=='__main__':
 o=P31/'practice';o.mkdir();t=time.monotonic()
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(extract,range(8)))
 dirs=[PD/'practice1',P23/'practice1',P25/'practice1',P22/'practice1'];ids=[np.unique(np.concatenate([np.load(p/f'data_{i}.npz')['id'] for i in range(8)])) for p in dirs];assert all(not np.intersect1d(x,y).size for ix,x in enumerate(ids) for y in ids[ix+1:]);np.savez_compressed(o/'ids.npz',D=ids[0],C=ids[1]);dump(o/'bound.json',dict(complete=True,groups_D_C_R_B=list(map(len,ids)),overlap=0,workers=rs,seconds=time.monotonic()-t,code=sha(P31/'binding431.py')));print(list(map(len,ids)))
