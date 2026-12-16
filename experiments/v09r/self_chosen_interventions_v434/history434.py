from public434 import *
FUT=8
def loadgroups(gs):
 b=read(HERE/'data'/'bound.json');items=[];known=set();sizes={}
 for g in gs:
  slabs=[]
  for r in b['workers']:
   if r['group']!=g:continue
   p=HERE/'data'/f"{g}{r['i']}.npz";assert sha(p)==r['sha']
   with np.load(p) as d:slabs.append(dict(d))
  full={k:np.concatenate([d[k] for d in slabs]) for k in slabs[0]};uu,ix=np.unique(full['ids'],return_index=True);assert not known.intersection(uu.tolist());known.update(uu.tolist());sizes[g]=len(uu);items.append({k:v[ix] for k,v in full.items()})
 return {k:np.concatenate([d[k] for d in items]) for k in items[0]},sizes
def features(e,g,q,a,b,c,d):
 o=np.eye(4,dtype='f4');return np.concatenate((e,np.stack((g-1,q),axis=-1),.5*(o[a]+o[c]),.5*(o[b]+o[d])),axis=-1).astype('f4')
def signs(y):return (1+np.sign(VEC[y].sum(-2))).astype(int)
class Samples:
 def __init__(self,d,idx,seed):
  self.d={k:v[idx] for k,v in d.items()};self.r=np.random.default_rng(seed);v=VEC[self.d['Y']];self.zero=np.stack((v[:,:,0]==v[:,:,1],v[:,:,2]==v[:,:,3]),2);counts=self.zero.sum(1);self.weights=(counts*(counts-1)).ravel().astype(float);self.weights/=self.weights.sum();self.ok=np.flatnonzero((counts>=2).any(1))
 def draw(self,n):
  R=self.r;idx=R.choice(len(self.weights),size=n,p=self.weights);i=idx//2;q=idx%2;ar=np.arange(n);av=self.zero[i,:,q];ob=R.random((n,24))+2*~av;prefix=np.argpartition(ob,1,axis=1)[:,:2];t,u=prefix.T
  r=R.random((n,24));r[ar[:,None],prefix]=2;rem=r.argsort(1);d=self.d;f=rem[:,5:5+FUT];slots=rem[:,:5];j=R.integers(5,size=n);slot=slots[ar,j]
  a=d['Z'];x=features(d['E'][i],d['G'][i],q,a[i,t,0],a[i,t,1+q],a[i,u,0],a[i,u,1+q]);s=d['S'][i[:,None],slots].astype('f4');s[q==1]=orientation(s[q==1],1);y0=d['Y'][i,slot];m0=d['M'][i,slot].astype(int);future=d['Y'][i[:,None],f]
  y=np.where(q,SWAP[y0],y0);m=np.where(q,(m0%4)*4+m0//4,m0);future=np.where(q[:,None],SWAP[future],future);return x,s,j,y,m,future,signs(future)
