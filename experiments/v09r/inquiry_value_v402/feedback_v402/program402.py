"""Standalone NumPy programs. No simulator, hidden root, reference or optimiser needed for inference."""
import numpy as np,hashlib
def oh(a,n=4):
 z=np.zeros(n,'f')
 if a is not None and a>=0:z[int(a)]=1
 return z
def totalu(r,y,g):return -1 if r&~y else int(bool((y&~r)&g))
def softplus(x):return np.logaddexp(0,x)
def rep(x):return np.asarray(x,'f')
class Rule:
 def __init__(self,nodes):self.nodes=nodes;self.id='tree_'+hashlib.sha256(repr(nodes).encode()).hexdigest()[:16]
 def evaluate(self,x):
  j=0
  while True:
   dim,cut,l,r,ans=self.nodes[j]
   if dim<0:return np.array(ans)
   j=l if x[dim]<=cut else r
 def action(self,X,n):
  v=self.evaluate(X);v[n]=0;a=int(np.argmax(v));return a if v[a]>0 else -1
def induce(X,Y,wt,leaves=12):
 # CART with missing untried actions, based on weighted dispersion of observed interventions. Feature, cut, direction and action are learned.
 # Split on actual visible measurements, not a list of task-specific causes.
 X=np.asarray(X,'f');Y=np.asarray(Y,'f');wt=np.array(wt,'f');ok=np.isfinite(Y);w=wt[:,None]*ok;S=w*np.nan_to_num(Y);dims=np.r_[75:81,83:131];nodes=[];root=np.zeros(4)
 def learn(ix,par,cap):
  k=len(nodes);nodes.append(None);ww=w[ix].sum(0);sy=S[ix].sum(0);mean=(sy+par*1.5)/(ww+1.5);nodes[k]=[-1,0,-1,-1,mean.tolist()]
  if cap<2 or len(ix)<12 or ww.sum()<3:return k
  xx=X[ix][:,dims];spl=np.quantile(xx,[.23,.5,.77],axis=0).astype('f');best=0;found=None
  for cut in spl:
   mask=(xx<=cut).astype('f');lw=mask.T@w[ix];rw=ww-lw;ls=mask.T@S[ix];rs=sy-ls;score=np.sum(ls**2/(lw+1.)+rs**2/(np.maximum(rw,0)+1.)-sy**2/(ww+1.),axis=1);score[(lw.sum(1)<2)|(rw.sum(1)<2)]=-1
   di=int(np.argmax(score))
   if score[di]>best:best=float(score[di]);found=(int(dims[di]),float(cut[di]),mask[:,di]>0)
  if found is not None:
   di,cu,mask=found;l=learn(ix[mask],mean,cap//2);r=learn(ix[~mask],mean,cap-cap//2);nodes[k]=[di,cu,l,r,mean.tolist()]
  return k
 learn(np.arange(len(X)),root,leaves);return Rule(nodes)
class Ridge:
 def __init__(self,d,n,r=6.):self.A=np.repeat(np.eye(d)[None]*r,n,axis=0);self.b=np.zeros((n,d));self.W=np.zeros((d,n));self.n=0
 def add(self,x,y,w=1.):
  xx=np.outer(x,x)*w
  for a,v in enumerate(y):
   if np.isfinite(v):self.A[a]+=xx;self.b[a]+=x*v*w
  self.n+=1
 def seal(self):self.W=np.stack([np.linalg.solve(a,b) for a,b in zip(self.A,self.b)],1)
def ph(x):return np.r_[1.,x[18:36],x[48:]].astype('f')
Z0=ph(np.zeros(83)).size
def prevec(x,el,ea):return np.r_[x,oh(el),oh(ea)].astype('f')
def sta(p):return np.r_[ph(p[:83]),p[83:]].astype('f')
def pid(v):
 e,l=v;return (e,l if isinstance(l,int) else l.id)
def canon(menu):
 ids={};m=[]
 for i,v in enumerate(menu):
  k=pid(v);j=ids.setdefault(k,i);m.append(j)
 return np.asarray(m,int)
def desc(v):return np.r_[oh(v[0]),oh(v[1] if isinstance(v[1],int) else 2,3),(len(v[1].nodes)/25 if not isinstance(v[1],int) else 0)].astype('f')
class Generator:
 def __init__(self,E,rule):self.E=E;self.rule=rule
 def menu(self,x,b,e,legal):
  vs=ph(x)@self.E;opt=np.flatnonzero(legal);other=[v for v in opt if v!=b and v!=e];eligible=other if other else opt;ea=int(max(eligible,key=lambda v:vs[v]));return prevec(x,e,ea),[(int(b),0),(e,0),(int(b),1),(e,1),(ea,0),(ea,self.rule)]
class Start:
 def __init__(self,gen,W=None,name='original'):self.gen=gen;self.W=W;self.name=name
 def choose(self,x,b,e,legal):
  p,m=self.gen.menu(x,b,e,legal)
  if self.W is None:return m[3]
  v=sta(p)@self.W;ix=np.flatnonzero(canon(m)==np.arange(len(m)));return m[max(ix,key=lambda j:v[j])]
def observed(pre,menu,z,g):
 tr=np.array([s[0] for s in z['tr']],'f');su=z['sub'];di=[s[2] for s in z['tr']];b=z['bit'];n=len(tr)
 return np.r_[pre,*[desc(v) for v in menu],np.arcsinh(tr[-1])/2,np.arcsinh(tr.mean(0))/2,oh(su[4]),oh(di[4]),oh(di[-1]),b&1,(b>>1)&1,n/14,np.mean(np.asarray(su)!=di),g==1].astype('f')
NX=91+7*8+18+12+5
def pairlist(c):
 ix=np.flatnonzero(c==np.arange(len(c)));return ix,np.asarray([(int(a),int(b)) for h,a in enumerate(ix) for b in ix[:h]],int)
class Density:
 def __init__(self,coef):self.coef=coef
 def latent(self,x):
  W,b,T,a,V,c=self.coef;return np.tanh(np.tanh(x@W.T+b)@T.T+a)
 def moments(self,x):
  z=self.latent(x)@self.coef[-2].T+self.coef[-1];return moments(z)
def moments(z):
 t=z.reshape(7,9);m=2*np.tanh(t[:,0]);g=np.tanh(t[:,1:4]);u=np.tanh(t[:,5:8]);C=g@g.T+np.diag(softplus(t[:,4]-2)+.001);R=u@u.T+np.diag(softplus(t[:,8]-2)+.001);return m.astype(float),C.astype(float),R.astype(float)
class Belief:
 def __init__(self,x,c,density,frequencies):
  self.x=x;self.c=c;self.ix,self.pairs=pairlist(c);self.m,self.C,self.R=density.moments(x);self.lat=density.latent(x);q=self.pairs;self.a,self.b=q[:,0],q[:,1];self.cov=self.C[:,self.a].T-self.C[:,self.b].T;self.diff=self.m[self.a]-self.m[self.b];i=np.arange(len(q));self.cv=self.cov[i,self.a]-self.cov[i,self.b];self.rv=self.R[self.a,self.a]+self.R[self.b,self.b]-2*self.R[self.a,self.b];self.den=self.rv+self.cv;self.K=self.cov/self.den[:,None]
  self.cat=frequencies[self.a,self.b].astype(float);self.cat/=self.cat.sum(1)[:,None];self.ii=np.array([k for k in self.ix if k!=0],int);self.Q=None
 def features(self):
  if self.Q is not None:return self.Q
  vals=np.arange(-2,3);mu=self.m;Y=mu[None,None,:]+self.K[:,None,:]*(vals[None,:,None]-self.diff[:,None,None]);choice=self.ix[np.argmax(Y[:,:,self.ix],axis=-1)];base=int(self.ix[np.argmax(mu[self.ix])]);mask=(choice!=base);best=np.max(Y[:,:,self.ix],axis=-1);beta=self.cat;opp=np.sum(beta*(best-Y[:,:,base]),axis=1);inf=(self.cov[:,self.ix]**2).sum(1)/self.den;gap=np.max(mu[self.ix])-mu;ta=np.eye(7)[self.a];tb=np.eye(7)[self.b];row=np.column_stack([ta,tb,self.diff,self.cv,self.rv,inf,opp,beta,(beta*mask).sum(1),gap[self.a],gap[self.b],np.full(len(ta),np.max(mu[self.ix])-mu[0]),self.cov[:,self.ix].max(1)-self.cov[:,self.ix].min(1),np.broadcast_to(self.lat,(len(ta),len(self.lat)))])
  self.Q=(row.astype('f'),inf,opp);return self.Q
 def first(self,idx,y,read=True):
  if read:
   m=self.m+self.K[idx]*(y-self.diff[idx]);C=self.C-np.outer(self.cov[idx],self.K[idx])
  else:m,C=self.m,self.C
  p=int(self.ii[np.argmax(m[self.ii])]);return p,m,C
 def second(self,p,m,C,y,read=True):
  delta=float(m[p]-m[0]);cv=C[p,p]+C[0,0]-2*C[p,0];rv=self.R[p,p]+self.R[0,0]-2*self.R[p,0];post=delta+cv/(cv+rv)*(y-delta) if read else delta
  return int(p if post>0 else 0),float(post)
 def all(self,y0,y1):
  q=np.arange(len(self.a));dy=y0[self.a]-y0[self.b];m=self.m[None,:]+self.K*(dy-self.diff)[:,None];p=self.ii[np.argmax(m[:,self.ii],1)];cov0=self.C[p,p]+self.C[0,0]-2*self.C[p,0];cv=cov0-(self.cov[q,p]-self.cov[q,0])**2/self.den;rv=self.R[p,p]+self.R[0,0]-2*self.R[p,0];u=m[q,p]-m[:,0];post=u+cv/(cv+rv)*(y1[p]-y1[0]-u);return np.where(post>0,p,0),p
class Questioner:
 def __init__(self,weights=None):self.weights=weights
 def predict(self,B):
  f,info,my=B.features()
  if self.weights is None:return my
  W,b,w,d=self.weights;t=np.tanh(f@W.T+b)@w.T+d;return 2*np.tanh(t[:,1])/(1+np.exp(-np.clip(t[:,0],-35,35)))
 def issue(self,B,role,rnd):
  f,info,my=B.features();q=self.predict(B)
  if role=='random':return int(rnd)
  if role=='information':return int(np.argmax(info))
  if role=='myopic':return int(np.argmax(my))
  if role=='late_only':
   a,b=B.c[4],B.c[2]
   return next((i for i,p in enumerate(B.pairs) if set(p)=={a,b}),int(rnd))
  return int(np.argmax(q))
