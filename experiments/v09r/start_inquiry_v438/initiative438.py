from data438 import *
# All splits here are by real root, before the new field. One node predicts both routes and the joint feedback forecasts.
DEPTHS=(0,2,4,6);SHRINK=(.35,.7,1.);TREES=96
def folded(root):
 return int.from_bytes(hashlib.blake2s(str(root).encode(),digest_size=4).digest(),'little')%5
def forest(X,Y,ri,seed):
 rg=np.random.default_rng(seed);nr=1+int(ri.max());roots=np.unique(ri);w=1/np.bincount(ri,minlength=nr)[ri];target=Y[:,0]-Y[:,1];base=np.average(Y,weights=w,axis=0);out=[]
 def build(st,es,lev,parent):
  mass=w[es].sum(); est=(w[es]@Y[es]+18*parent)/(mass+18)
  node={'v':est.tolist()};ws=w[st];sw=ws.sum()
  if lev==6 or sw<42:return node
  # Compete raw and memory-derived perspectives; no named map rule or fixed feature determines the treatment.
  features=np.r_[rg.choice(114,14,False),rg.choice(X.shape[1]-114,min(X.shape[1]-114,14),False)+114];vals=X[np.ix_(st,features)]
  ts=target[st];qs=np.quantile(vals,[.2,.4,.6,.8],axis=0);side=vals[:,None,:]<=qs[None,:,:];ww=np.einsum('i,ijk->jk',ws,side);ss=np.einsum('i,ijk->jk',ts*ws,side)
  right=sw-ww;ok=(ww>=18)&(right>=18);score=np.where(ok,ss**2/np.maximum(ww,1e-8)+(ws@ts-ss)**2/np.maximum(right,1e-8),-np.inf)
  if not ok.any():return node
  ia,jj=np.unravel_index(np.argmax(score),score.shape);col=int(features[jj]);thr=float(qs[ia,jj]);a=side[:,ia,jj];b=X[es,col]<=thr
  node.update(c=col,t=thr,l=build(st[a],es[b],lev+1,est),r=build(st[~a],es[~b],lev+1,est));return node
 for _ in range(TREES):
  perm=rg.permutation(roots);half=len(perm)//2;mask=np.isin(ri,perm[:half]);tree_base=np.average(Y[~mask],weights=w[~mask],axis=0);tr=build(np.flatnonzero(mask),np.flatnonzero(~mask),0,tree_base);out.append(tr)
 return dict(base=base.tolist(),trees=out)
def predict(f,X,depth,rho):
 base=np.asarray(f['base']);X=np.asarray(X);result=np.zeros((len(X),len(base)))
 if depth==0:return np.tile(base,(len(X),1))
 def look(t,ids,lev):
  if not len(ids):return
  if lev==depth or 'c' not in t:result[ids]+=np.array(t['v']);return
  a=X[ids,t['c']]<=t['t'];look(t['l'],ids[a],lev+1);look(t['r'],ids[~a],lev+1)
 for t in f['trees']:look(t,np.arange(len(X)),0)
 return base+rho*(result/len(f['trees'])-base)
def report_one(p):
 d=p[6:21].reshape(5,3);pr=p[21:30].reshape(3,3)
 return dict(adv=float(p[0]-p[1]),a=p[:2].tolist(),gain=p[2:4].tolist(),cost=p[4:6].tolist(),hyp=d.sum(0).tolist(),diag_joint=d.tolist(),practice_joint=pr.tolist())
def fit():
 o=H/'fit';o.mkdir();start=time.time();directory=H/'labels_fixed';records=[];parts=[]
 for tag in ('old','calread','fresh'):
  for i in range(8):
   a=rd(directory/f'{tag}_{i}.json');src=directory/f'{tag}_{i}.jsonl.gz';assert a['sha']==dig(src);parts.append(a)
   with gzip.open(src,'rb') as ff:records+=list(map(json.loads,ff))
 X=np.asarray([z['x'] for z in records]);Y=np.array([np.r_[z['v'],np.ravel(z['jd']),np.ravel(z['jp'])] for z in records]);roots=np.array([z['root'] for z in records]);rid,inv=np.unique(roots,return_inverse=True);dev=np.array([folded(r)==0 for r in roots]);assert not set(roots[dev])&set(roots[~dev])
 w=1/np.bincount(inv)[inv];score=lambda a:float(np.average(a,weights=w[dev]));f=forest(X[~dev],Y[~dev],inv[~dev],43816771);grid=[];target=Y[dev,0]-Y[dev,1]
 for dep in DEPTHS:
  for rho in (SHRINK if dep else (0.,)):
   pp=predict(f,X[dev],dep,rho);pred=pp[:,0]-pp[:,1];grid.append(dict(depth=dep,rho=rho,mse=score((pred-target)**2),frac_d=score(pred>0),policy_a=score(np.where(pred>0,Y[dev,0],Y[dev,1])),two_routes=[score(Y[dev,0]),score(Y[dev,1])]))
 best=min(grid,key=lambda z:(z['mse'],z['depth'],z['rho']));ff=forest(X,Y,inv,43835771);dst=o/'forest.json.gz'
 with gzip.open(dst,'xt',encoding='utf8',compresslevel=4) as fp:fp.write(enc(ff))
 wr(o/'history_roots.json',rid.tolist());wr(o/'lock.json',dict(best=best,grid=grid,trees=TREES,features=X.shape[1],n=len(X),roots=len(rid),build_roots=len(set(roots[~dev])),dev_roots=len(set(roots[dev])),corpora={a:sum(z['n'] for z in parts if z['corpus']==a) for a in ('old','calread','fresh')},labels=parts,forest=dig(dst),code=dig(Path(__file__)),protocol=dig(H/'PROTOCOL.md'),labeler=dig(H/'learn438b.py'),seconds=time.time()-start,utc=time.time()));print(best,flush=True)
def load_forest():
 l=rd(H/'fit'/'lock.json');p=H/'fit'/'forest.json.gz';assert dig(p)==l['forest']
 with gzip.open(p,'rb') as f:ff=json.load(f)
 return ff,l['best']['depth'],l['best']['rho']
if __name__=='__main__':fit()

