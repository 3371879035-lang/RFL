"""The actor sees only pre-action information. Fit the effect on actual outcome facts, not a target action."""
import numpy as np,torch,copy
from torch import nn
from torch.nn import functional as F0
from ports395 import XN,FN,hashcode,uof
UT=np.array([[uof(t//16,(t//4)%4,g)-uof(t//16,t%4,g) for t in range(64)] for g in range(4)],np.float32)
METHODS=('scalar','terminal','scrambled','aligned')
def events(F,qs):
 return np.stack([np.where(np.isfinite(F[:,j]),(F[:,j]>v).astype(int),2) for j,v in qs],axis=1)
def invent(D,ids,K):
 F=D['F'][ids];T=D['T'][ids];group=D['pair'][ids]*2+(D['g'][ids]==2);R=(hashcode(D['root'][ids],395702)%4)!=0;H=~R;N=32;counts=lambda z,n:np.bincount(z,minlength=n).reshape(-1,64)
 glob=(np.bincount(T[R],minlength=64)+.5);glob=glob/glob.sum()
 c0=counts(group[R]*64+T[R],N*64);p0=(c0+8*glob[None,:])/(c0.sum(1,keepdims=True)+8);prior=p0[group[H],T[H]];options=[]
 for j in range(F.shape[1]):
  x=F[:,j];av=x[R&np.isfinite(x)];u=np.unique(av)
  if len(u)<2:continue
  pos=np.unique(np.clip(np.searchsorted(u,np.quantile(av,[.2,.5,.8]),side='right')-1,0,len(u)-2))
  for ix in pos:
   v=float((u[ix]+u[ix+1])*.5);ev=np.where(np.isfinite(x),x>v,2).astype(int)
   if min(np.sum((ev==z)&R) for z in (0,1))<4:continue
   tag=group*3+ev;ct=counts(tag[R]*64+T[R],N*3*64);pr=(ct+12*np.repeat(p0,3,axis=0))/(ct.sum(1,keepdims=True)+12);gain=float(np.log(pr[tag[H],T[H]]/prior).mean());options.append((gain,j,v,ev))
 qs=[];ss=[];vv=[]
 for g,j,v,e in sorted(options,key=lambda q:(-q[0],q[1],q[2])):
  if any(np.mean(e==o)>.97 or np.mean(np.where(e==2,2,1-e)==o)>.97 for o in ss):continue
  qs.append((j,v));ss.append(e);vv.append(g)
  if len(qs)==K:break
 assert len(qs)>0;return qs,vv
class Net(nn.Module):
 def __init__(self,d,K,nm):
  super().__init__();self.k=K;self.nm=nm;w=56;self.body=nn.Sequential(nn.Linear(d,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU());self.out=nn.Linear(w,64 if nm!='scalar' else 1)
  if nm=='scalar':nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
  if nm=='process':
   self.f=nn.Linear(w,K*3);self.rel=nn.Linear(w,K*3*8);self.lift=nn.Parameter(torch.randn(K,8,64)*.03)
 def forward(self,X):
  h=self.body(X);out=self.out(h)
  if self.nm!='process':return out
  f=self.f(h).reshape(-1,self.k,3);c=torch.einsum('nked,kdt->nket',self.rel(h).reshape(-1,self.k,3,8),self.lift);return out,f,out[:,None,None,:]+c
def fit_net(X,V,T,E,G,nm,steps,seed):
 torch.manual_seed(seed);rng=np.random.default_rng(seed+17);k=E.shape[1];m=Net(X.shape[1],k,nm);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001);x=torch.tensor(X);v=torch.tensor(V);t=torch.tensor(T);e=torch.tensor(E);y=torch.tensor(UT[G,T]);lk=[]
 if nm!='scalar':
  with torch.no_grad():m.out.bias.copy_(torch.log((torch.bincount(t,minlength=64)+.5)/(len(T)+32)))
 for step in range(steps):
  ix=rng.integers(len(x),size=min(112,len(x)));p=m(x[ix])
  if nm=='scalar':loss=F0.smooth_l1_loss(v[ix]+p[:,0],y[ix],beta=.5)
  elif nm=='terminal':loss=F0.cross_entropy(p,t[ix])
  else:
   base,f,cond=p;ee=e[ix];sub=cond[torch.arange(len(ix))[:,None],torch.arange(k)[None,:],ee];loss=F0.cross_entropy(base,t[ix])+F0.cross_entropy(f.flatten(0,1),ee.flatten())+F0.cross_entropy(sub.reshape(-1,64),t[ix,None].expand(-1,k).reshape(-1))
  opt.zero_grad();loss.backward();opt.step();lk.append(float(loss.detach()))
 return m.eval(),[float(np.mean(lk[:8])),float(np.mean(lk[-8:]))]
def stack(P,default,n0):
 w=default.copy()
 if len(P):
  for _ in range(18):
   resp=P*w[None,:];resp/=np.maximum(resp.sum(1,keepdims=True),1e-20);w=(n0*default+resp.sum(0))/(n0+len(P))
 return w
class Belief:
 def __init__(self,data,config,seed,full=True,gen=0):
  self.gen=gen;D=data;ids=np.arange(len(D['T']));rng=np.random.default_rng(seed);fold=hashcode(D['root'],395631)%5;tr=ids[fold!=0];ca=ids[fold==0]
  # Preserve new, personally bought facts without dropping the shared inherited experience. Root fold prevents reuse as independent calibration.
  def cap(ids,n):
   if len(ids)<=n:return ids
   recent=ids[-min(n//3,len(ids)):];rest=ids[:-len(recent)];return np.r_[rng.choice(rest,size=n-len(recent),replace=False),recent]
  tr=cap(tr,config['fitcap']);ca=cap(ca,config['calcap']);assert len(tr)>1 and len(ca);self.qs,gain=invent(D,tr,config['gates']);ee=events(D['F'],self.qs);es=ee[tr];self.k=l=len(self.qs);self.mu=D['x'][tr].mean(0);self.sd=D['x'][tr].std(0)+.2;X=(D['x']-self.mu)/self.sd;d=X.shape[1];self.local=np.array([i for i,n in enumerate(XN) if n.startswith('t4_') or n.startswith('anchor4_') or n=='goal_is_on_time']+list(range(len(XN),d)));xx=X[tr];origin=np.arange(len(tr))
  # A single root is represented at most once in each within-pair permutation (recorded separately if source histories share roots).
  scramble=origin.copy()
  for g in np.unique(D['pair'][tr]):
   ii=origin[D['pair'][tr]==g]
   if len(ii)>1:
    pp=rng.permutation(ii);scramble[pp]=np.roll(pp,1)
  self.nets={};self.mix={};self.detail=dict(generation=gen,training=len(tr),calibration=len(ca),recorded=len(ee),questions=[[FN[j],v,float(g)] for (j,v),g in zip(self.qs,gain)],same_root_scramble_fraction=float(np.mean(D['root'][tr][scramble]==D['root'][tr])),loss={})
  me=METHODS if full else ('aligned',)
  for nnm in me:
   if nnm in ('scalar','terminal'):
    m,ls=fit_net(xx,D['v'][tr],D['T'][tr],es,D['g'][tr],nnm,config['epochs'],seed);self.nets[nnm]=m;self.detail['loss'][nnm]=ls
   else:
    ms=[];V=es if nnm=='aligned' else es[scramble]
    for b,mat in enumerate((xx[:,self.local],xx)):
     m,ls=fit_net(mat,D['v'][tr],D['T'][tr],V,D['g'][tr],'process',config['epochs'],seed+71*b);ms.append(m);self.detail['loss'][nnm+str(b)]=ls
    self.nets[nnm]=ms;pred=self.components(nnm,X[ca]);self.mix[nnm]=self.calibrate(pred,D['T'][ca],ee[ca],D['pair'][ca])
  self.detail['mixture']={n:{str(q):[p.tolist() for p in v] for q,v in mm.items()} for n,mm in self.mix.items()}
 def components(self,name,X):
  b=[];ep=[];cp=[]
  with torch.no_grad():
   for i,m in enumerate(self.nets[name]):
    base,fe,co=m(torch.tensor(X[:,self.local] if not i else X));b.append(base.softmax(-1).numpy());ep.append(fe.softmax(-1).numpy());cp.append(co.softmax(-1).numpy())
  return np.stack(b,1),np.stack(ep,1),np.stack(cp,1)
 def calibrate(self,raw,T,E,G):
  bas,ep,cp=raw;eu=np.einsum('nmje,nmjet->nmjt',ep,cp);n=len(T);k=self.k;ii=np.arange(n);tp=bas[ii,:,T];pj=np.stack([ep[ii,:,j,E[:,j]] for j in range(k)],1);tjc=np.stack([eu[ii,:,j,T] for j in range(k)],1)
  def calc(ids,prev=None):
   w0=stack(tp[ids],np.array([.5,.5]) if prev is None else prev[0],10 if prev is None else 28)
   we=np.stack([stack(pj[ids,j],np.array([.5,.5]) if prev is None else prev[1][j],10 if prev is None else 28) for j in range(k)])
   tck=np.c_[tp@w0,(tjc*we[None,:,:]).sum(2)];wk=stack(tck[ids],np.ones(k+1)/(k+1) if prev is None else prev[2],12 if prev is None else 32);return w0,we,wk
  glob=calc(ii);return {-1:glob,**{int(g):calc(ii[G==g],glob) for g in np.unique(G)}}
 def predict(self,X,v,G,R,detail=False):
  xx=(X-self.mu)/self.sd;out={};ut=UT[G]
  with torch.no_grad():
   for nm,m in self.nets.items():
    if nm=='scalar':out[nm]={'ds':v+m(torch.tensor(xx))[:,0].numpy()};continue
    if nm=='terminal':
     pt=m(torch.tensor(xx)).softmax(-1).numpy();out[nm]={'ds':(ut*pt).sum(1),'pt':pt};continue
    ba,ep,co=self.components(nm,xx);n=len(X);wp=self.mix[nm];w0,we,wq=(np.stack([wp.get(int(g),wp[-1])[j] for g in R]) for j in range(3));ef=np.einsum('nmje,njm->nje',ep,we);eu=np.einsum('nmje,nmjet,njm->njt',ep,co,we);pt=(ba*w0[:,:,None]).sum(1)*wq[:,:1]+np.einsum('nj,njt->nt',wq[:,1:],eu);v0=(pt*ut).sum(1)
    if detail:
     # Hypothetical value conditional on observing the chosen fact; never substitute an unobserved fact into an action.
     num=np.einsum('nmje,nmjet,nt,njm->nje',ep,co,ut,we,optimize=True);ev=num/np.maximum(ef,1e-10);sense=np.maximum(0,(ef*np.abs(ev)).sum(2)-np.abs(num.sum(2)));js=.5*np.abs(ep[:,0]-ep[:,1]).sum(2);question=(.02+sense)*js*wq[:,1:];idx=np.argmax(question,axis=1);t=np.arange(n)
     out[nm]=dict(ds=v0,pt=pt,ef=ef,views=ep,question=question,ev=ev,j=idx,qs=self.qs)
    else:out[nm]=dict(ds=v0,pt=pt)
  return out

