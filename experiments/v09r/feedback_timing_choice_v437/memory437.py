"""Build a read-only experiential library; all distributional tables used by the learner come exclusively from donor/train roots."""
from world437 import *
F=HOME/'fit';NEAR=80;LAND=16;SM=1.
def split(x):return int.from_bytes(hashlib.blake2s(str(int(x)).encode(),digest_size=4).digest(),'little')%20
def smooth(a,base,s=SM):return (a+s*base)/(a.sum(-1,keepdims=True)+s)
def pooled(a,mask=None):
 if mask is None:mask=np.ones(a.shape[-1])
 n=a.sum(0,dtype='f8')+.01*mask
 return n/n.sum(-1,keepdims=True)
def neighbors(x,m,land,drop=None):
 # Prescreen by public features, not test labels; neural learner reranks and mixes the retained historical roots.
 dis=np.einsum('nd,nd->n',m-x,m-x,optimize=False)
 if drop is not None:dis[drop]=np.inf
 ind=np.argpartition(dis,NEAR-1)[:NEAR];seen=set(ind);ind=list(ind)
 for g in land:
  if g!=drop and g not in seen:ind.append(int(g));seen.add(g)
  if len(ind)==NEAR+LAND:break
 return np.asarray(ind,'i4')
def build():
 d=rd(HOME/'experience'/'done.json');chunks=[];src=Counter()
 for s in d['workers']:
  for v in s['parts']:
   src[v['source']]+=v['rows'];p=HOME/'experience'/f"{v['source']}_{v['i']}.npz";assert dig(p)==v['sha']
   with np.load(p) as f:chunks.append(dict(f))
 allx={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]};ix=np.unique(allx['id'],return_index=True)[1];raw={k:v[ix] for k,v in allx.items()};del chunks,allx
 f=np.array([split(v) for v in raw['id']]);tr=np.flatnonzero(f<14);dev=np.flatnonzero((f>=14)&(f<17));cal=np.flatnonzero(f>=17);assert len(tr)>NEAR+2*LAND
 for k,v in raw.items():np.save(F/('all_'+k+'.npy'),v)
 for k,v in [('train',tr),('dev',dev),('cal',cal)]:np.save(F/(k+'.npy'),v)
 X=raw['x'];mu=X[tr].mean(0);sd=np.maximum(X[tr].std(0),.15);X=np.clip((X-mu)/sd,-8,8).astype('f4');xx=X[tr];land=np.random.default_rng(437892).permutation(len(tr))[:NEAR+LAND+1];fromtr={v:i for i,v in enumerate(tr)}
 N=np.array([neighbors(z,xx,land,fromtr.get(j)) for j,z in enumerate(X)]);np.save(F/'neighbors.npy',N);np.save(F/'xx.npy',X)
 np.savez(F/'scale.npz',mu=mu,sd=sd,land=land)
 n=len(tr);ii=np.arange(n)[:,None];m,z,pc,br,co=(raw[k][tr] for k in ('m','wait','waitcost','branch','cost'));mask=np.array([0,1,1,1,1,1,1,1,0])
 # Float32 tables are mmap-shared by field workers. Rare/unknown contexts borrow only training-bank frequencies.
 ma=np.empty((n,4,M),'f4');ww=np.empty((n,4,M,WAIT,6),'f4');wc=np.empty((n,4,M,3),'f4')
 for d in range(4):
  md=m[:,:,d];a=np.zeros((n,M),'f4');np.add.at(a,(ii,md),1);ma[:,d]=smooth(a,pooled(a))
  for q in range(WAIT):
   t=np.zeros((n,M,6),'f4');np.add.at(t,(ii,md,z[:,:,d,q]),1);ww[:,d,:,q]=smooth(t,pooled(t))
  for h in range(3):
   t=np.zeros((n,M),'f4');np.add.at(t,(ii,md),pc[:,:,d,h]);g=(t.sum(0)+1)/(a.sum(0)+1);wc[:,d,:,h]=(t+g)/(a+1)
 la=np.empty((n,5,9),'f4')
 for j in range(5):
  a=np.zeros((n,9),'f4');np.add.at(a,(ii,br[:,:,j]),1);la[:,j]=smooth(a,pooled(a,mask))
 for k,a in [('initp',ma),('waitp',ww),('waitprice',wc),('B',la),('newprice',co.mean(1).astype('f4'))]:np.save(F/(k+'.npy'),a)
 wr(F/'ready.json',dict(complete=True,train=len(tr),dev=len(dev),cal=len(cal),roots=len(f),raw=src,sha=dig(HOME/'experience'/'done.json'),code=dig(Path(__file__)),utc=time.time()))
def mem(k):return np.load(F/(k+'.npy'),mmap_mode='r')
if __name__=='__main__':
 F.mkdir();wr(F/'building.json',dict(utc=time.time()));build()

