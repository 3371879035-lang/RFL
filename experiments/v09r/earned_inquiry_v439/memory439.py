from data439 import *
from scipy.spatial import cKDTree
G=H.parent/'feedback_timing_choice_v437';T438=H.parent/'start_inquiry_v438';LAG=(1,4,7);LOCAL=12;QQ=15;OO=20
def visible(rules,raw,v,y):
 ctr={int(a):b for a,b in raw['ctrl'].items()};r=[*np.eye(3)[v-1],*np.eye(9)[y],*np.eye(4)[raw['ref']['bit']],raw['ref']['steps']]
 for mask in (0,v):
  z=ctr[mask];ar=np.asarray([t[0][1:9] for t in z['tr']],float);seq=z['tr'];r.extend([*np.eye(4)[z['bit']],len(seq),*ar.mean(0),*ar[-1]])
  for tm,_,_ in rules:
   for t in (tm,tm+1):
    r.extend([1,*ar[t],*np.eye(4)[z['sub'][t]],*np.eye(4)[seq[t][2]]] if t<len(seq) else [0]*17)
 return np.asarray(r,'f4')
def panel(q,raw,cs):
 ctr={int(a):b for a,b in raw['ctrl'].items()};sig=[];cost=[]
 for d,(a,b) in enumerate(ED):
  t,fr,to=q['r'][d//2];l,h=ctr[a],ctr[b];n,m=len(l['tr']),len(h['tr'])
  key=0 if t>=n else 1 if l['sub'][t]!=fr else 2 if l['tr'][t][2]==h['tr'][t][2] else 3
  for lag in LAG:
   u=t+lag
   g=0 if n<=u and m<=u else 1 if m<=u else 2 if n<=u else 3 if l['tr'][u][0][1:9]==h['tr'][u][0][1:9] else 4
   sig.append(key*5+g);cost.append(min(n,u)+min(m,u))
 rf=raw['ref'];base=ctr[0]
 for v in (1,2,3):
  cy=e.code(e.terms(ctr[v]['bit'],rf['bit'],q['g'])-e.terms(base['bit'],rf['bit'],q['g']));assert cy==cs[v-1];sig.append(cy);cost.append(rf['steps']+len(base['tr'])+len(ctr[v]['tr']))
 return sig,cost
def chunk(t):
 corpus,i=t;bank,k=frozen();o={'old':G/'field','calread':S/'field','prevtrain':T438/'practice','prevtest':T438/'field','fresh':H/'practice'}[corpus];f=o/f'run_{i}.jsonl.gz';assert dig(f)==rd(o/f'exit_{i}.json')['sha'];res={x:[] for x in ('id','x','v','r','y','c','z','p')}
 with gzip.open(f,'rb') as fp:
  for tag,obj in map(json.loads,fp):
   if tag in ('root','case','start'):
    q=obj['q'] if tag=='root' else obj[0];v=bare(bank.scene(q['x'],k));rr=[];ys=[];cs=[];zz=[];pp=[]
   if tag=='held':
    raw,ed,whole=obj;assert raw['t']==40+len(rr)+len(zz)
    if len(rr)<8:
     y=whole[v-1];rr.append(visible(q['r'],raw,v,y));ys.append(y);cs.append(raw['ref']['steps']+len(raw['ctrl']['0']['tr'])+len(raw['ctrl'][str(v)]['tr']))
    else:
     z,p=panel(q,raw,whole);zz.append(z);pp.append(p)
   if tag=='end':
    assert len(rr)==8 and len(zz)==40 and obj==q['root'];vals=[obj,q['x'],v,rr,ys,cs,zz,pp]
    for a,vv in zip(res,vals):res[a].append(vv)
 dst=H/'library'/f'{corpus}_{i}.npz'
 assert not dst.exists();np.savez_compressed(dst,**{n:np.asarray(v,dtype=('f4' if n in ('x','r') else 'i8' if n=='id' else 'i2')) for n,v in res.items()})
 meta=dict(corpus=corpus,i=i,n=len(res['id']),source=dig(f),sha=dig(dst));wr(dst.with_suffix('.json'),meta);return meta
def bucket(n):return int.from_bytes(hashlib.blake2s(str(int(n)).encode(),digest_size=4).digest(),'little')%10
def neighbor_indices(x,tree,X,root,ids,anchors):
 ix=np.atleast_1d(tree.query(x,k=76)[1]);seen=set();res=[]
 for j in list(ix)+list(anchors):
  id0=int(ids[j])
  if id0==root or id0 in seen:continue
  seen.add(id0);res.append(int(j))
  if len(res)==32:break
 for j in anchors:
  id0=int(ids[j])
  if id0!=root and id0 not in seen:res.append(int(j));seen.add(id0)
  if len(res)==40:break
 assert len(res)==40;return res
def assemble():
 o=H/'library';chunks=[];parts=[]
 for name in ('old','calread','prevtrain','prevtest','fresh'):
  for i in range(8):
   p=o/f'{name}_{i}.npz';s=rd(p.with_suffix('.json'));assert dig(p)==s['sha'];parts.append(s)
   with np.load(p) as f:chunks.append(dict(f))
 X={n:np.concatenate([z[n] for z in chunks]) for n in chunks[0]};id=X['id'];tr=np.flatnonzero([bucket(i)<8 for i in id]);dev=np.flatnonzero([bucket(i)>=8 for i in id]);assert not set(id[tr])&set(id[dev])
 out=H/'arrays';out.mkdir();a=X['x'];r=X['r'];mu=a[tr].mean(0);sd=np.maximum(a[tr].std(0),.2);mr=r[tr].mean((0,1));sr=np.maximum(r[tr].std((0,1)),.2);x=np.clip((a-mu)/sd,-7,7).astype('f4');rr=np.clip((r-mr)/sr,-7,7).astype('f4');don=x[tr];nt=cKDTree(don);anchor=np.random.default_rng(4394551).permutation(len(don))[:80];near=np.array([neighbor_indices(v,nt,don,int(idd),id[tr],anchor) for v,idd in zip(x,id)],'i4')
 z=X['z'][tr];pc=X['p'][tr];N=len(tr);obs=np.zeros((N,QQ,OO),'f4');sp=np.zeros_like(obs);ii=np.arange(N)[:,None]
 for j in range(QQ):
  np.add.at(obs[:,j],(ii,z[:,:,j]),1);np.add.at(sp[:,j],(ii,z[:,:,j]),pc[:,:,j])
 legal=np.ones((QQ,OO));legal[LOCAL:]=0;legal[LOCAL:,[1,2,3,4,5,6,7]]=1;base=obs.sum(0)+.1*legal;base=base/base.sum(-1,keepdims=True);freq=((obs+base)/(40+1)).astype('f4')
 globp=(sp.sum(0)+pc.mean((0,1))[:,None])/(obs.sum(0)+1);prices=((sp+2*globp)/(obs+2)).astype('f4');assert np.allclose(freq.sum(-1),1,atol=1e-5)
 for n,val in dict(id=id,x=x,r=rr,rs=rr.mean(1)[tr],v=X['v'],y=X['y'],c=X['c'],z=X['z'],tr=tr,dev=dev,don=don,near=near,freq=freq,prices=prices).items():np.save(out/(n+'.npy'),val)
 np.savez(out/'scale.npz',mu=mu,sd=sd,mr=mr,sr=sr,anchors=anchor)
 wr(out/'ready.json',dict(utc=time.time(),cases=len(id),roots=len(set(id)),train_cases=len(tr),train_roots=len(set(id[tr])),dev_cases=len(dev),dev_roots=len(set(id[dev])),parts=parts,extract=dig(Path(__file__)),protocol=dig(H/'PROTOCOL.md')));print('ready',len(id),len(tr),len(dev),flush=True)
def ar(n):return np.load(H/'arrays'/(n+'.npy'),mmap_mode='r')
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('names',nargs='+');a=ap.parse_args();(H/'library').mkdir(exist_ok=True)
 if a.names==['assemble']:assemble()
 else:
  with ProcessPoolExecutor(8) as pool:rr=list(pool.map(chunk,[(t,i) for t in a.names for i in range(8)]))
  print([(s['corpus'],s['n']) for s in rr],flush=True)

