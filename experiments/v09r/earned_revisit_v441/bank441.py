from world441 import *
from scipy.linalg import eigh
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
def isdev(rt):return hh('development441:'+str(int(rt)))%4==0
def load_practice():
 s=rd(W/'practice'/'done.json')['shards'];parts=[]
 for a in s:
  p=W/'practice'/f"data_{a['i']}.npz";assert dig(p)==a['data']
  with np.load(p) as f:parts.append(dict(f))
 return {k:np.concatenate([u[k] for u in parts]) for k in parts[0]}
def zscore(x,m,sd):return np.clip((x-m)/sd,-7,7)
class Codec:
 def __init__(self,d):
  for k in ('xm','xs','coef','fs','axes','es','centers'):setattr(self,k,np.asarray(d[k]))
 def base(self,x):
  xx=zscore(np.asarray(x),self.xm,self.xs);return np.einsum('...k,vkf->...vf',np.concatenate([xx,np.ones((*xx.shape[:-1],1))],axis=-1),self.coef)
 def token(self,base,f,v):
  z=((f-base[v])/self.fs)@self.axes/self.es;return int(((self.centers-z)**2).sum(-1).argmin())
def fit_code(d,tr):
 x=d['x'][tr].astype('f8');f=d['f'][tr].astype('f8');xm=x.mean(0);xs=np.maximum(x.std(0),.15);xx=np.c_[zscore(x,xm,xs),np.ones(len(x))];G=xx.T@xx+np.diag(np.r_[np.full(len(xm),.035*len(x)),1.e-9]);coef=np.linalg.solve(G, (xx.T@f.mean((1,2)).reshape(len(x),-1))).reshape(len(xm)+1,4,-1).transpose(1,0,2)
 resid=f-np.einsum('ik,vkf->ivf',xx,coef)[:,None,None];fs=np.maximum(np.sqrt(np.mean(resid**2,(0,1,2,3))),.04);resid/=fs
 # Learn a direction only if a between-visit difference in a public trajectory recurs in disjoint repeats. No law or reset labels, no tuning to scores.
 u=resid[:,:,::2].mean(2);v=resid[:,:,1::2].mean(2);a=(u[:,0]-u[:,1]).reshape(-1,len(fs));b=(v[:,0]-v[:,1]).reshape(-1,len(fs));S=(a.T@b+b.T@a)/(2*len(a));r=resid.reshape(-1,len(fs));M=r.T@r/len(r)+.08*np.eye(len(fs));val,mat=eigh(S,M);axes=mat[:,-3:];z=r@axes;es=np.maximum(z.std(0),.05);z/=es;ix=np.random.default_rng(44107311).choice(len(z),min(42000,len(z)),replace=False);centers,_=kmeans2(z[ix],NC,iter=36,minit='++',seed=44107019)
 return dict(xm=xm,xs=xs,coef=coef,fs=fs,axes=axes,es=es,centers=centers,eigen=val[-3:])
def tables(d,codec):
 x=d['x'];base=codec.base(x);f=d['f'];sy=np.empty(f.shape[:-1],dtype='i1')
 for j in range(len(x)):
  z=((f[j]-base[j])/codec.fs)@codec.axes/codec.es;sy[j]=((z[...,None,:]-codec.centers)**2).sum(-1).argmin(-1)
 n,H,T=sy.shape[:3];zz=np.empty((n,H,T,NQ),'i1');price=np.empty_like(zz);zz[:,:,:,:4]=sy;price[:,:,:,:4]=np.minimum(LIMIT,d['c'])
 for j,(a,b) in enumerate(PAIRS):
  zz[:,:,:,j+4]=5*sy[:,:,:,b]+d['v'][:,:,:,b]-d['v'][:,:,:,a]+2;price[:,:,:,j+4]=d['ref']+d['c'][:,:,:,a]+d['c'][:,:,:,b]
 return zz,price
def build():
 d=load_practice();tr=np.asarray([not isdev(rt) for rt in d['root']]);t=fit_code(d,tr);codec=Codec(t);zz,pc=tables(d,codec);n=len(d['x'][tr])*2;obs=zz[tr].reshape(n,32,NQ);prices=pc[tr].reshape(n,32,NQ).mean(1)
 freq=np.zeros((n,NQ,NZ));ii=np.arange(n)[:,None]
 for q in range(NQ):np.add.at(freq[:,q],(ii,obs[:,:,q]),1)
 legal=np.ones((NQ,NZ));legal[:4,NC:]=0;prior=freq.sum(0)+legal*.20;prior/=prior.sum(1,keepdims=True);prob=(freq+2*prior)/(32+2)
 o=W/'fit';o.mkdir();np.savez_compressed(o/'bank.npz',**t,root=d['root'][tr],x=zscore(d['x'][tr],t['xm'],t['xs']),prob=prob.astype('f4'),costs=prices.astype('f4'))
 np.savez_compressed(o/'dev.npz',root=d['root'][~tr],x=d['x'][~tr],z=zz[~tr],cost=pc[~tr]);z=dict(utc=time.time(),total=len(tr),donor_cases=int(tr.sum()),dev_cases=int((~tr).sum()),donor_roots=len(set(d['root'][tr])),dev_roots=len(set(d['root'][~tr])),codec_criterion='repeatable public-response contrasts over disjoint tapes of anonymous visits',shapes=[f for f in d['f'].shape],eigen=t['eigen'].tolist(),bank=dig(o/'bank.npz'),dev=dig(o/'dev.npz'),code=dig(Path(__file__)));wr(o/'bank.json',z);print(enc(z),flush=True)
class Library:
 def __init__(self):
  with np.load(W/'fit'/'bank.npz') as f:d=dict(f)
  self.codec=Codec(d);self.x=d['x'];self.rt=d['root'];self.tree=cKDTree(self.x);self.p=d['prob'].astype('f8');self.p/=self.p.sum(2,keepdims=True);self.c=d['costs'].astype('f8')
 def task(self,x):
  xx=zscore(np.asarray(x),self.codec.xm,self.codec.xs);dist,j=self.tree.query(xx,k=min(100,len(self.rt)));sel=[];seen=set();ds=[]
  for k,d in zip(j,dist):
   if self.rt[k] in seen:continue
   sel.append(k);seen.add(self.rt[k]);ds.append(d)
   if len(sel)==20:break
  # Equal prior over both anonymous response templates of the same donor; no order flag exposed.
  j=(2*np.asarray(sel)[:,None]+np.arange(2)).ravel();dd=np.asarray(ds);w=np.exp(-2*(dd-dd.min())/max(np.median(dd),1.));w=np.repeat(w/w.sum()/2,2)
  return w,self.p[j],self.c[j],self.codec.base(x)
if __name__=='__main__':build()

