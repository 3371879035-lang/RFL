"""Competing, learned conditional explanations of measured action effects; no simulator truth in this module."""
from data396 import *
M=5
A_NAMES=('uncorrected','pooled','own_side','opposite_side','neural')
FN396=list(XN)+['submitted4_'+str(i) for i in range(4)]+['receipt_delta_'+str(i) for i in range(7)]+['natural5_'+str(i) for i in range(4)]+['actual4_'+str(i) for i in range(4)]+['learned_'+str(i) for i in range(12)]
def raw(z):return np.c_[z['x'],z['o']]
def joint_probs(p,v):
 t=p[...,None,:]*v;return t/np.maximum(t.sum(-1,keepdims=True),1e-20)
class Encoder(nn.Module):
 def __init__(self,n):
  super().__init__();self.e=nn.Sequential(nn.Linear(n+4,56),nn.SiLU(),nn.Linear(56,12),nn.Tanh());self.fact=nn.Linear(12,9);self.path=nn.Linear(12,12*4);nn.init.zeros_(self.fact.weight);nn.init.zeros_(self.fact.bias)
 def forward(self,x):
  h=self.e(x);return h,self.fact(h),self.path(h)
def pieces(p,obs,ix,cal,feat,C):
 # Proposal induction and selection use separate root folds; forecasts retain original probabilities within each physical change signature.
 n=len(ix);lam=C['prior_count'];prior=np.ones(9,np.float64)
 if not n:return dict(d=0,cut=0,pool=prior,sides=np.stack((prior,prior)),gain=0.,nc=0)
 p0=p[ix].astype(float);z=obs[ix];s=EYE9[z].astype(float);px=(p0.sum(0)+.5)/(n+4.5);py=(s.sum(0)+lam*px)/(n+lam);pool=(s.sum(0)+lam*px)/(p0.sum(0)+lam*px);ft=feat[ix];q=np.quantile(ft,[.2,.5,.8],axis=0).T.astype(np.float32);ds=np.repeat(np.arange(ft.shape[1]),3);t=q.ravel();V0=(ft[:,ds]>t);num=V0.sum(0);sel=(num>=4)&(n-num>=4);ds0,ts=ds[sel],t[sel];h=V0[:,sel].astype(float)
 if not len(ds0) or not len(cal):return dict(d=0,cut=0,pool=pool,sides=np.stack((pool,pool)),gain=0.,nc=0)
 c1=h.T@s;bx=h.T@p0;b1=(c1+lam*py)/(bx+lam*px);b0=(s.sum(0)-c1+lam*py)/(p0.sum(0)-bx+lam*px);p2=p[cal].astype(float);f=obs[cal];on=feat[cal][:,ds0]>ts;zz=np.arange(len(f))
 def ll(mul):return np.log(np.maximum(1e-30,mul[:,f].T))-np.log(np.maximum(1e-30,p2@mul.T))
 zz=np.where(on,ll(b1),ll(b0)).mean(0);undo=ll(pool[None,:]).mean();ii=int(np.argmax(zz));return dict(d=int(ds0[ii]),cut=float(ts[ii]),pool=pool,sides=np.stack((b0[ii],b1[ii])),gain=float(zz[ii]-undo),nc=len(ds0))
class Condition:
 def __init__(self,D,C,seed,gen):
  self.generation=gen;self.seed=seed;ids=np.arange(len(D['T']));rng=np.random.default_rng(seed);torch.manual_seed(seed);fold=hashcode(D['root'],396811)%5;ix=ids[fold<=1];grow=ids[(fold==2)|(fold==3)];cal=ids[fold==4]
  def cap(x,n):
   if len(x)<=n:return x
   nn=n//2;return np.r_[rng.choice(x[:-nn],n-nn,replace=False),x[-nn:]]
  ix=cap(ix,C['cap']);grow=cap(grow,C['cap']);cal=cap(cal,C['cap']//2);Q=raw(D);self.mu=Q[ix].mean(0);self.sd=Q[ix].std(0)+.18;xx=(Q-self.mu)/self.sd;aa=D['a'];sf=DEL[D['T']];w=self.net=Encoder(xx.shape[1]);opt=torch.optim.AdamW(w.parameters(),lr=.0025,weight_decay=.002);X=torch.tensor(np.c_[xx,np.eye(4,dtype=np.float32)[aa]]);y=torch.tensor(sf,dtype=torch.long);f=torch.tensor(D['A']);bp=torch.tensor(np.log(np.maximum(D['p'],1e-20)));lk=[]
  for n in range(C['epochs']):
   i=ix[rng.integers(len(ix),size=min(104,len(ix)))];h,p,af=w(X[i]);loss=F.cross_entropy(bp[i]+p,y[i])+F.cross_entropy(af.reshape(-1,4),f[i].flatten());opt.zero_grad();loss.backward();opt.step();lk.append(float(loss.detach()))
  self.net.eval()
  with torch.no_grad():hn=w.e(X).numpy()
  feat=np.c_[Q,hn];self.rules={a:pieces(D['p'],sf,grow[aa[grow]==a],cal[aa[cal]==a],feat,C) for a in range(4)}
  self.w=np.full((4,M),1/M);self.sham=self.w.copy();self.fresh=self.w.copy();self.diag=dict(n=len(sf),encoder=len(ix),grow=len(grow),score=len(cal),loss=[float(np.mean(lk[:5])),float(np.mean(lk[-5:]))],rules={str(a):[FN396[t['d']],t['cut'],t['gain'],t['nc']] for a,t in self.rules.items()})
 def parts(self,X,o,pp,nu,nom):
  n=len(X);Q=np.c_[X,o];xx=(Q-self.mu)/self.sd;ac=np.broadcast_to(np.eye(4,dtype=np.float32),(n,4,4));x=np.concatenate((np.broadcast_to(xx[:,None],(n,4,xx.shape[1])),ac),axis=-1)
  with torch.no_grad():h,eta,aux=self.net(torch.tensor(x));h=h.numpy();em=eta.softmax(-1).numpy()
  pools=np.stack([self.rules[a]['pool'] for a in range(4)]);ls=[];cs=[]
  for a in range(4):
   q=self.rules[a];j=q['d'];ft=Q[:,j] if j<Q.shape[1] else h[:,a,j-Q.shape[1]];ind=(ft>q['cut']).astype(int);cs.append(ind);ls.append(np.stack([q['sides'][ind],q['sides'][1-ind]],axis=1))
  cond=np.stack(ls,1);rr=np.concatenate((np.ones((n,4,1,9)),np.broadcast_to(pools[None,:,None],(n,4,1,9)),cond,em[:,:,None,:]),axis=2);yr=pp[:,:,None,:]*rr;norm=yr.sum(3);prob=yr/norm[:,:,:,None];v=(nu[:,:,None,:]*rr).sum(3)/norm
  # Self-comparison is a do-identity, not an estimated decision threshold.
  ii=np.flatnonzero(nom>=0);v[ii,nom[ii]]=0.;prob[ii,nom[ii]]=EYE9[4];return dict(p=prob,v=v,side=np.stack(cs,1))
 def action(self,parts,nom,mode='personal'):
  w=self.sham if mode=='misbound' else self.fresh if mode=='before_receipts' else self.w;val=np.einsum('nam,am->na',parts['v'],w);return choice(val,nom)
 def measured(self,Q,f1,f2,a,i,j):
  pre=self.w[a].copy()
  def posterior(w,pair):
   # In situ two distinct actual contexts. Update after both results; no repeat of this evidence in this generation.
   z=np.log(np.maximum(w,1e-240))+np.log(np.maximum(pair[0],1e-20))+np.log(np.maximum(pair[1],1e-20));z=np.exp(z-z.max());return z/z.sum()
  pa=Q['p'][i,a];pb=Q['p'][j,a];self.w[a]=posterior(pre,(pa[:,f1],pb[:,f2]));self.sham[a]=posterior(self.sham[a],(pa[:,f2],pb[:,f1]));return pre,self.w[a].copy()
def choice(v,n):
 ans=np.argmax(v,axis=1);ii=np.arange(len(n));return np.where(n<0,-3,np.where(v[ii,np.maximum(0,n)]>=v[ii,ans],n,ans)).astype(int)
def clone(s):
 import copy
 return copy.deepcopy(s)

