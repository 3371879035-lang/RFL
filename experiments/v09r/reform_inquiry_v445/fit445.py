from field445b import *
from itertools import combinations
AP=list(combinations(range(4),2))
def readphase(ph,keys):
 done=rd(W/ph/'done.json');rs=[]
 for sh in done['shards']:
  path=W/ph/f"data_{sh['i']}.npz";assert dig(path)==sh['data']
  with np.load(path) as d:rs.append({k:d[k] for k in keys})
 return {k:np.concatenate([a[k] for a in rs]) for k in keys}
def rearrange(R,rt,state,inc,fit):
 out=R.copy();moved=0
 for tx in (False,True):
  for s in range(3):
   for I in range(4):
    g=np.flatnonzero((fit==tx)&(state==s)&(inc==I))
    if len(g)<2:continue
    groups=np.unique(rt[g]);order={int(a):hh('permute445:'+str(a)) for a in groups};ind=g[np.argsort([order[int(r)] for r in rt[g]],kind='stable')];n=np.unique(rt[ind],return_counts=True)[1]
    if n.max()*2>len(ind):continue
    j=np.roll(ind,int(n.max()));assert np.all(rt[ind]!=rt[j]);out[ind]=R[j];moved+=len(j)
 return out,moved
def rawmom(x,R,w,mask):
 ww=w[mask];v=x[mask];y=R[mask];su=ww.sum()
 if su==0:
  d=x.shape[-1];return [0.,np.zeros(d),np.zeros(4),np.zeros((d,d)),np.zeros((d,4))]
 p=ww/su;xm=v.mean(1);fl=v.reshape(-1,v.shape[-1]);W2=np.repeat(p/v.shape[1],v.shape[1])
 return [su,p@xm,p@y,fl.T@(fl*W2[:,None]),xm.T@(p[:,None]*y)]
def shrink(own,pool):
 n=own[0];k=n/(n+64.);return [n,*[k*a+(1-k)*b for a,b in zip(own[1:],pool[1:])]]
def ridge(train,val):
 n,x,r,xx,xr=train;cov=xx-np.outer(x,x);b=np.linalg.solve(cov+np.diag(.2*np.maximum(0,cov.diagonal())+.03),xr-np.outer(x,r))
 _,u,v,vxx,vxr=val;CX=vxx-np.outer(x,u)-np.outer(u,x)+np.outer(x,x);CR=vxr-np.outer(u,r)-np.outer(x,v)+np.outer(x,r)
 g=[] 
 for i,j in AP:
  theta=b[:,i]-b[:,j];g.append(2*theta@(CR[:,i]-CR[:,j])-theta@CX@theta)
 return b,np.asarray(g)
def main():
 out=W/'fit';out.mkdir();ts=time.time();d=readphase('practice_b',('rt','mem','prior','y','L','D'));n=len(d['rt']);rt=np.repeat(d['rt'],2);roots,iv,ct=np.unique(rt,return_inverse=True,return_counts=True);w=1/ct[iv];f=np.array([hh('train445:'+str(r))%4!=0 for r in rt]);state=d['mem'][...,0].ravel();inc=d['mem'][...,5].ravel();Y=d['y'][:,:,1::2].mean(2).reshape(-1,4);pred=d['prior'].reshape(-1,4);R=Y-Y[np.arange(len(Y)),inc,None]-pred
 assert np.allclose(R[np.arange(len(R)),inc],0);bad,moved=rearrange(R,rt,state,inc,f)
 dose=np.array([hh('dose445:'+str(r))%4==0 for r in rt]);modes=('context','pool','shuffled','quarter');arr={}
 for lab in ('L','D'):
  D=d[lab].shape[-1];X=d[lab].reshape(n*2,16,24,D)
  for key in modes:
   arr[key+lab+'B']=np.empty((3,24,D,4));arr[key+lab+'G']=np.empty((3,24,6));arr[key+lab+'X']=np.empty((3,24,D));arr[key+lab+'R']=np.empty((3,24,4))
  for q in range(24):
   x=X[:,:,q,:].astype('f8')
   for key,labels,used in (('context',R,np.ones(len(f),bool)),('shuffled',bad,np.ones(len(f),bool)),('quarter',R,dose)):
    folds=(f&used,~f&used);pool=[rawmom(x,labels,w,z) for z in folds];bc,gc=ridge(*pool)
    for s in range(3):
     st=[shrink(rawmom(x,labels,w,z&(state==s)),r) for z,r in zip(folds,pool)];bb,gg=ridge(*st)
     for k0,B0,G0,t0 in ([(key,bb,gg,st[0]),('pool',bc,gc,pool[0])] if key=='context' else [(key,bb,gg,st[0])]):
      arr[k0+lab+'B'][s,q]=B0;arr[k0+lab+'G'][s,q]=G0;arr[k0+lab+'X'][s,q]=t0[1];arr[k0+lab+'R'][s,q]=t0[2]
 p=out/'moments.npz';np.savez_compressed(p,**arr);meta=dict(utc=time.time(),seconds=time.time()-ts,roots=len(roots),fit_roots=len(set(rt[f])),held_roots=len(set(rt[~f])),visits=len(rt),root_overlap=len(set(rt[f])&set(rt[~f])),states=np.bincount(state,minlength=3),shuffled_cross_root=moved,quarter_roots=len(set(rt[dose])),quarter_fit_roots=len(set(rt[dose&f])),quarter_held_roots=len(set(rt[dose&~f])),dose_design=dig(W/'DOSE.md'),weights=dig(p),practice=dig(W/'practice_b'/'done.json'),model=dig(W/'MODEL.md'),source=dig(Path(__file__)),gmax={k:((arr[k+'LG']+arr[k+'DG'])/2).max(axis=(1,2)) for k in modes});wr(out/'lock.json',meta);print(enc(meta),flush=True)
if __name__=='__main__':main()

