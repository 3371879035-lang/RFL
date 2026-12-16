"""Read only already executed V442 practice paths. Match every side trajectory to the V443 empirical library."""
from base444 import *
def sidebank(roads,rules):
 roads=roads[0::2];n=len(roads);ob=np.zeros((n,4,15,8),'i2');act=np.full((n,4,15),-1,'i2');ll=np.empty((n,4),'i2')
 for j,z in enumerate(roads):
  for a in range(4):
   tr=z['ctrl'][str(a)]['tr'];l=len(tr);ll[j,a]=l;ob[j,a,:l]=[v[0][1:9] for v in tr];act[j,a,:l]=[v[2] for v in tr]
 ds=[];co=[]
 for qi in range(len(QUERY)):
  a,b,t,end=descriptor(qi,rules);active=ll[:,a]>end;ex=ll[:,a]>t;v=act[:,a,t];ds.append(np.c_[active,ex,*[ex&(v==j) for j in range(4)],(ob[:,a,end]-ob[:,a,t])*active[:,None]]);co.append(np.minimum(ll[:,a],end))
 d=np.stack(ds,1).astype('i2');c=np.stack(co,1).astype('u1');a,_,t,stop=descriptor(7,rules);assert d[0,7].tolist()==sreceipt(roads[0]['ctrl'][str(a)],t,stop);return d,c
def build(i):
 out=N/'bank';raw=P/'practice'/f'raw_{i}.jsonl.gz';sgn=rd(P/'practice'/f'exit_{i}.json')['raw'];assert dig(raw)==sgn
 with np.load(OLD/'bank'/f'part_{i}.npz') as pre:roots=pre['rt'];lives=pre['D'][...,0]
 orders=[];SS=[];CS=[]
 with gzip.open(raw,'rb') as fp:
  for line in fp:
   ty,v=json.loads(line)
   if ty=='case':s=v;rr=[[],[]]
   elif ty=='future':
    b,t,road=v;assert t==64+len(rr[b]);rr[b].append(road)
   elif ty=='end':
    j=len(orders);assert s['root']==v==roots[j] and list(map(len,rr))==[32,32];z=[sidebank(roads,s['r']) for roads in rr];D=np.asarray([a[0] for a in z]);assert np.array_equal(D[...,0],lives[j]);orders.append(v);SS.append(D);CS.append([a[1] for a in z])
 p=out/f'part_{i}.npz';assert not p.exists();np.savez_compressed(p,rt=orders,S=SS,cost=CS);return dict(i=i,n=len(orders),raw=sgn,sha=dig(p))
def main():
 o=N/'bank';o.mkdir();wr(o/'start.json',dict(utc=time.time(),design=dig(N/'PROTOCOL.md'),source=dig(Path(__file__))))
 with ProcessPoolExecutor(8) as p:rs=list(p.map(build,range(8)))
 wr(o/'done.json',dict(utc=time.time(),shards=rs));print(enc([s['n'] for s in rs]),flush=True)
if __name__=='__main__':main()
