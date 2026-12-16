"""Learn an action table for possible *single-path* receipts. Unseen branch occurrences are draws, never practice labels."""
from receipt_data395 import np,torch,hashcode
from belief395 import UT
from torch import nn
from torch.nn import functional as Fn
METHOD=('process','end','scalar','early')
NAMES=('original','natural','open','live','sampled','end_live','scalar_live','early_direct')
def norm(x):return x.mean(0),x.std(0)+.18
def mlp(d,o):return nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,o))
class Response:
 def __init__(self,D,C,seed,gen):
  self.gen=gen;tr=np.flatnonzero(hashcode(D['root'],395953)%5!=0);ca=np.flatnonzero(hashcode(D['root'],395953)%5==0);un=lambda ids:ids[np.sort(np.unique(np.stack((D['root'][ids],D['u'][ids]),1),axis=0,return_index=True)[1])];U=un(tr);V=un(ca);torch.manual_seed(seed);rng=np.random.default_rng(seed);self.mu,self.sd=norm(D['x'][U]);self.ou,self.os=norm(D['o'][U]);xo=(D['x']-self.mu)/self.sd;o=(D['o']-self.ou)/self.os;obs=o[U];K=C['codes'];self.K=K;cent=[obs[rng.integers(len(U))]];dist=((obs-cent[0])**2).sum(1)
  for j in range(1,K):
   ce=obs[int(rng.choice(len(U),p=dist.astype(float)/dist.astype(float).sum()))];cent.append(ce);dist=np.minimum(dist,((obs-ce)**2).sum(1))
  Z=np.stack(cent)
  for _ in range(18):
   g=((obs[:,None]-Z[None,:])**2).sum(2).argmin(1)
   for k in range(K):
    if np.any(g==k):Z[k]=obs[g==k].mean(0)
  self.centres=Z;codes=self.encode(D['o']);self.pnet=mlp(xo.shape[1],K);opt=torch.optim.AdamW(self.pnet.parameters(),lr=.002);X=torch.tensor(xo);Y=torch.tensor(codes)
  for _ in range(C['epochs']):
   idx=rng.choice(U,size=min(128,len(U)));loss=Fn.cross_entropy(self.pnet(X[idx]),Y[idx]);opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   raw=self.pnet(X[V]);temps=(.65,.85,1.,1.3,1.8);self.temp=temps[int(np.argmin([float(Fn.cross_entropy(raw/z,Y[V])) for z in temps]))];prob=(raw/self.temp).softmax(1).numpy()
  freq=(np.bincount(codes[U],minlength=K)+1)/(len(U)+K);self.dist=freq;self.mods={};self.detail=dict(generation=gen,tr=len(tr),val=len(ca),unique_prefix_train=len(U),unique_prefix_val=len(V),bins=np.bincount(codes[U],minlength=K).tolist(),temp=self.temp,cal_code_accuracy=float(np.mean(prob.argmax(1)==codes[V])),calcode_nll=float(-np.log(np.maximum(prob[np.arange(len(V)),codes[V]],1e-15)).mean()),freq_nll=float(-np.log(freq[codes[V]]).mean()),fit={})
  Zcode=np.eye(K,dtype=np.float32)[codes];ZA=np.eye(4,dtype=np.float32)[D['a']];T=torch.tensor(D['T']);A=torch.tensor(D['A']);H=A.shape[1];self.H=H
  for role in METHOD:
   torch.manual_seed(seed+833);rng=np.random.default_rng(seed+431);nm=1 if role=='scalar' else 64+H*4 if role in ('early','process') else 64;xx=torch.tensor(np.c_[xo,Zcode if role!='early' else np.zeros_like(Zcode),ZA]);m=mlp(xx.shape[1],nm);opt=torch.optim.AdamW(m.parameters(),lr=.0018,weight_decay=.002);target=torch.tensor(UT[D['g'],D['T']])
   if role!='scalar':
    with torch.no_grad():m[-1].bias[:64].copy_(torch.log((torch.bincount(T[tr],minlength=64)+.5)/(len(tr)+32)))
   losslog=[]
   for step in range(C['epochs']):
    idx=rng.choice(tr,size=min(160,len(tr)));p=m(xx[idx])
    if role=='scalar':loss=Fn.smooth_l1_loss(p[:,0],target[idx],beta=.5)
    else:
     loss=Fn.cross_entropy(p[:,:64],T[idx])
     if role in ('process','early'):loss=loss+Fn.cross_entropy(p[:,64:].reshape(-1,4),A[idx].flatten())
    opt.zero_grad();loss.backward();opt.step();losslog.append(float(loss.detach()))
   self.mods[role]=m.eval();self.detail['fit'][role]=[float(np.mean(losslog[:16])),float(np.mean(losslog[-16:]))]
 def encode(self,o):
  t=(o-self.ou)/self.os;return ((t[:,None,:]-self.centres[None])**2).sum(2).argmin(1)
 def tables(self,x,g):
  n=len(g);K=self.K;xx=(x-self.mu)/self.sd;co=np.broadcast_to(np.eye(K,dtype=np.float32)[None,:,None,:],(n,K,4,K));ac=np.broadcast_to(np.eye(4,dtype=np.float32)[None,None],(n,K,4,4));xc=np.broadcast_to(xx[:,None,None,:],(n,K,4,xx.shape[1]));u={};belief={};factual={}
  with torch.no_grad():
   pi=(self.pnet(torch.tensor(xx))/self.temp).softmax(1).numpy()
   for nm,m in self.mods.items():
    F=np.concatenate((xc,co if nm!='early' else np.zeros_like(co),ac),axis=3);q=m(torch.tensor(F));p=q[...,:64].softmax(-1).numpy() if nm!='scalar' else None;v=np.einsum('nkaz,nz->nka',p,UT[g]) if p is not None else q[...,0].numpy();u[nm]=v;belief[nm]=p
    if nm in ('process','early'):factual[nm]=q[...,64:].reshape(n,K,4,self.H,4).softmax(-1).numpy()
  return dict(pi=pi,u=u,term=belief,fact=factual)
 @staticmethod
 def positive(s):return np.where(np.max(s,axis=-1)>0,np.argmax(s,axis=-1),-1)
 def precommit(self,out,uniforms):
  pi=out['pi'];u=out['u'];K=pi.shape[1];avg=np.einsum('nk,nka->na',pi,u['process']);opp=self.positive(avg);by=self.positive(u['process']);ix=np.minimum(K-1,(uniforms[:,None]>pi.cumsum(1)).sum(1));smp=by[np.arange(len(ix)),ix];expect=np.einsum('nk,nk->n',pi,np.maximum(0,u['process'].max(2)))-np.maximum(0,avg.max(1))
  return dict(open=opp,live=by,sampled=smp,fake_code=ix,end_live=self.positive(u['end']),scalar_live=self.positive(u['scalar']),early_direct=self.positive(u['early'][:,0]),model_value_of_observing=expect)

