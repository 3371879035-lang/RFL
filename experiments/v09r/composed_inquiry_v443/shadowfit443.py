"""Readers fitted only on practice; selecting a row from already signed prospective tables."""
from learn443 import *
NAMES=('rt','inc','x','ab','mu','loss','y','valid')
RK=np.array([1,2,3,0,4]);LAMS=(.1,1.,10.)
def losses(d):
 n=len(d['rt']);mu=d['mu'];p=np.zeros((*mu.shape[:-1],4));order=np.array([[j for j in range(4) if j!=i] for i in d['inc']]);np.put_along_axis(p,np.broadcast_to(order[:,None,None,None,:],mu.shape),mu,axis=-1)
 a,b=np.moveaxis(d['ab'],-1,0);dhat=np.take_along_axis(p,a[...,None,None],axis=-1)[...,0]-np.take_along_axis(p,b[...,None,None],axis=-1)[...,0]
 ar=np.arange(n)[:,None,None];br=np.arange(2)[None,:,None];Y=d['y'].mean(2);truth=Y[ar,br,a]-Y[ar,br,b];return dict(whole=d['loss'],margin=(dhat-truth[...,None])**2)
def choose(X,model):
 if model['kind']=='constant':return np.full(X.shape[:-1],model['index'],dtype='i1')
 score=model['mean']+((X-model['xm'])/model['sd'])@np.asarray(model['coef']);return RK[score[...,RK].argmin(-1)]
def fit_one(X,L,w,tr,de):
 x=X[tr];d=L[tr];u=w[tr]/w[tr].sum();m=u@d;r=d-d[:,1,None];rm=u@r;xm=u@x;sd=np.sqrt(u@(x-xm)**2);sd[sd<1.e-8]=1.;Z=(x-xm)/sd;A=Z.T@(u[:,None]*Z);b=Z.T@(u[:,None]*(r-rm))
 mods=[dict(kind='constant',index=int(RK[m[RK].argmin()]))]
 for l in LAMS:mods.append(dict(kind='conditional',ridge=l,xm=xm.tolist(),sd=sd.tolist(),coef=np.linalg.solve(A+l*np.eye(len(xm)),b).tolist(),mean=rm.tolist()))
 y=L[de];v=w[de]/w[de].sum();err=[];dist=[]
 for model in mods:
  k=choose(X[de],model);err.append(float(v@y[np.arange(len(y)),k]));dist.append(np.bincount(k,minlength=5).tolist())
 best=int(np.argmin(err));return dict(global_model=mods[0],selected=mods[best],chosen=best,dev_losses=err,dev_reader_counts=dist,train_constant_losses=m.tolist(),dev_mask_loss=float(v@y[:,1]))
def main():
 dd=loadz('practice',NAMES);n=len(dd['rt']);rt=np.repeat(dd['rt'],4);root,iv,nc=np.unique(dd['rt'],return_inverse=True,return_counts=True);w=np.repeat(1./nc[iv],4);valid=dd['valid'].ravel();f=np.array([hh('learn443:'+str(r))%10 for r in rt]);tr=(f<6)&valid;de=(f>=6)&valid;X=dd['x'][...,3,:].reshape(n*4,-1);out={name:fit_one(X,L.reshape(-1,5),w,tr,de) for name,L in losses(dd).items()}
 lock=dict(utc=time.time(),fit=out,n_practice=n,train_roots=len(set(rt[tr])),dev_roots=len(set(rt[de])),valid_train=int(tr.sum()),valid_dev=int(de.sum()),practice=dig(H/'practice'/'done.json'),code=dig(Path(__file__)),design=dig(H/'READER_ADDENDUM.md'));wr(H/'fit'/'reader_shadow_lock.json',lock);print(enc({k:[o['chosen'],o['global_model']['index'],o['dev_losses'],o['dev_reader_counts'][o['chosen']]] for k,o in out.items()}),flush=True)
if __name__=='__main__':main()
