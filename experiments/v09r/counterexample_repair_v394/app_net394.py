"""Cross-fitted, practice-supervised applicability. No outcomes, sampling flags or after-action features at deployment."""
import numpy as np,torch
from torch import nn
AR=('uniform','failed_only','pooled','ipw','plugin','augmented')
def pad(h,n=5):
 y=np.zeros(n,np.float32);y[h+1]=1;return y
def desc(z,h,j,r,ret):
 from hyp394 import match,apply
 x=z['x'][h];a=int(z['base'][h]);old,_=apply(ret,x,a,z['legal'][h]);return np.r_[x,pad(r['u']),pad(r['v']),np.eye(3,dtype=np.float32)[j],float(match(r['gate'],x)),float(r['u']==a),float(r['u']==old),float(r['v']>=0),float(bool(r['after'])),pad(old)].astype(np.float32)
def train(x,y,w,n,seed,sc=None):
 x=np.asarray(x,np.float32);y=np.asarray(y,np.float32).reshape(-1,3);w=np.asarray(w,np.float32);assert len(x)==len(y)==len(w)>0 and w.min()>0
 mu,sd=(x.mean(0),x.std(0)+.1) if sc is None else sc;torch.manual_seed(seed)
 # Identical learnable final form and optimizer length in all six arms. Different uncertainty targets come from real practice.
 net=nn.Sequential(nn.Linear(x.shape[1],40),nn.SiLU(),nn.Linear(40,24),nn.SiLU(),nn.Linear(24,3));net[-1].bias.data.zero_()
 opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001);rng=np.random.default_rng(seed);X=torch.tensor((x-mu)/sd);Y=torch.tensor(y);W=torch.tensor(w/w.mean());losses=[]
 for i in range(n):
  ids=rng.integers(len(x),size=min(192,len(x)));ef=(net(X[ids])-Y[ids]).square().mean(1);loss=(W[ids]*ef).mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
 return dict(net=net,mu=mu,sd=sd,loss=[float(np.mean(losses[:16])),float(np.mean(losses[-16:]))],updates=n)
def pred(m,x):
 with torch.no_grad():return m['net'](torch.tensor((np.asarray(x,np.float32)-m['mu'])/m['sd'])).numpy()
def fit(p,C,seed):
 X=np.concatenate([q['x'] for q in p]);D=np.concatenate([q['d'] for q in p]);A=np.concatenate([q['arm'] for q in p]);F=np.concatenate([q['f'] for q in p]);pi=np.concatenate([q['pi'] for q in p]);Q=np.concatenate([q['q'] for q in p]);fold=np.concatenate([q['fold'] for q in p]);r=np.concatenate([q['ids'] for q in p]);N=len(D);sel=A[:,0];sel0=A[:,1];ok=sel|sel0;assert np.isfinite(D[ok]).all() and np.isnan(D[~ok]).all()
 sc=(X.mean(0),X.std(0)+.1);models={};details={};D3=np.stack([D,D>0,D<0],1).astype(np.float32)
 def one(n,x,y,w):
  if not len(x):details[n]=dict(trials=0,updates=0);models[n]=None;return
  models[n]=train(x,y,w,C['final_updates'],seed,sc);details[n]=dict(trials=len(x),loss=models[n]['loss'],sum_weights=float(w.sum()),ess=float(w.sum()**2/(w@w)),updates=C['final_updates'])
 for n,mask,wt in [('uniform',sel0,1/Q),('failed_only',sel&F,1/Q),('pooled',sel,1/Q),('ipw',sel,1/(Q*pi))]:
  one(n,X[mask],D3[mask],wt[mask])
 XF=np.c_[X,F.astype(np.float32)];aux=np.full((N,3),np.nan,np.float32);sss=(XF.mean(0),XF.std(0)+.1);detail=[]
 for side in (0,1):
  tr=(fold!=side)&sel;va=fold==side
  if not tr.any():aux[va]=0;detail.append(dict(side=side,trained=0));continue
  m=train(XF[tr],D3[tr],1/(Q[tr]*pi[tr]),C['nuisance_updates'],seed+117+side,sss);aux[va]=pred(m,XF[va]);detail.append(dict(side=side,trained=int(tr.sum()),loss=m['loss'],updates=m['updates']))
 aug=aux.copy();aug[sel]+=(D3[sel]-aux[sel])/(Q[sel]*pi[sel])[:,None]
 one('plugin',X,aux,np.ones(N,np.float32));one('augmented',X,aug,np.ones(N,np.float32))
 return models,dict(N=N,distinct_origins=len(np.unique(r)),nuisance=detail,network=details,estimand='eligible (root,whole program) cells, equal cell weight',training_rescues=int((D[sel]>0).sum()),training_harms=int((D[sel]<0).sum()))
def decision(models,x):
 out={}
 for n,m in models.items():
  f=pred(m,x) if m is not None and len(x) else np.zeros((len(x),3),np.float32);a=int(np.argmax(f[:,0])) if len(f) else -1
  out[n]=(a if a>=0 and f[a,0]>0 else -1,f.tolist())
 return out

