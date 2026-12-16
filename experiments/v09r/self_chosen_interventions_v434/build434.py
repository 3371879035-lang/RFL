import sys
from pathlib import Path
P=Path(__file__).resolve().parent;sys.setrecursionlimit(4000);sys.path.insert(0,str(P.parent/'intervention_questions_v433'))
from base433 import *
import public434 as pub
P=pub.HERE
def part(arg):
 nm,i=arg;src={'D':PD,'R':P25,'B':P22,'C':P23}[nm]/'practice1';f=src/f'data_{i}.npz';au=read(src/'audit.json');assert sha(f)==next(w['sha'] for w in au['workers'] if w['i']==i)
 with np.load(f) as z:d={s:z[s] for s in ('id','track','window','first','root','px','stats','receipt','inc','Y')}
 E=embed(loadall()[0],d['root'],d['px'],d['stats'],d['first'],d['receipt'],d['inc']);n=len(E);S=np.empty((n,24,pub.BASE+2*pub.ARM),np.float16);Y=np.empty((n,24),np.uint8);M=np.empty_like(Y);Z=np.empty((n,24,3),np.uint8);G=np.empty(n,np.uint8);ix=0
 for fd in sorted((src/'capture'/str(i)).glob('window_*')):
  _,wi,k=fd.name.split('_');r0=read(fd/'records.json');raw={}
  with gzip.open(fd/'chronology.jsonl.gz','rb') as fh:
   for line in fh:
    if b'"label19"' not in line[:96]:continue
    _,wa,a=json.loads(line)
    if a[1]=='label19' and a[2] in ('episode','ref','edit','whole') and 24<=a[5]<48:raw[wa,a[3]]=a
  for u in r0['study']:
   r=r0['rows'][u];wa=int(u.split(':')[0]);ta=targets(r);ss=int(d['first'][ix]);g=r['g'];G[ix]=g;assert r['rt']==d['id'][ix] and d['window'][ix]==int(wi) and d['track'][ix]==int(k=='T');ps=programs(r['opts']);pair=[ta[ss],ta[1-ss]];rules=[[r['opts'][a] for a in ps[tar]] for tar in pair]
   for t,(bs,rs,vs) in enumerate(r['future19']):
    b=raw[wa,bs];bt,bsub=tracepair(b);bb=b[8];ref=raw[wa,rs][6][7];rec=[raw[wa,vs[str(j)]] for j in pair];S[ix,t]=pub.descriptor(bt,bsub,bb,g,rules);states=[endbit(a) for a in rec];Z[ix,t]=[bb,*states];mc=[pub.proc(bt,bsub,*tracepair(a)) for a in rec];M[ix,t]=4*mc[0]+mc[1];a,c=np.asarray([splitutility(bb,ref,end,g) for end in states]).T;Y[ix,t]=pub.ycode(a,c);assert np.array_equal(a-c,d['Y'][ix,t,[ss,1-ss]])
   ix+=1
 assert ix==n;out=P/'data'/f'{nm}{i}.npz';np.savez_compressed(out,ids=d['id'],E=E.astype('f4'),G=G,S=S,Y=Y,M=M,Z=Z);return dict(group=nm,i=i,n=n,sha=sha(out),source=sha(f))
if __name__=='__main__':
 (P/'data').mkdir();tm=time.monotonic()
 with ProcessPoolExecutor(8) as pool:ws=list(pool.map(part,[(nm,i) for nm in 'DRBC' for i in range(8)]))
 pub.write(P/'data'/'bound.json',dict(complete=True,workers=ws,code=sha(Path(__file__)),protocol=sha(P/'PROTOCOL.md'),seconds=time.monotonic()-tm));print([(w['group'],w['i'],w['n']) for w in ws],flush=True)
