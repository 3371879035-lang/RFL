"""No simulator, tape index, test data, root id or result file in a case-level evidence decision."""
from memory437 import F,mem,neighbors
from world437 import np,V,EFFECT,WAIT,SW,PR,Q,M,LAGS,EDGEQ,rd,dig
EYE=np.eye(3)[EFFECT];U=np.asarray(V,dtype='f8')
def norm(x):return x/x.sum()
def soft(x):return norm(np.exp(x-x.max()))
def info(j):
 a=j.sum(1);b=j.sum(0);i,jj=np.nonzero(j>0);return float(np.sum(j[i,jj]*np.log(j[i,jj]/(a[i]*b[jj]))))
def mode(q):return 'wait' if q<SW else 'switch' if q<PR else 'whole'
class Bank:
 def __init__(self):
  self.fit=rd(F/'trained.json');self.net=[]
  for mm in self.fit['members']:
   r=mm['selected'];p=F/r['file'];assert dig(p)==r['sha']
   with np.load(p) as z:self.net.append({k:v.astype('f8') for k,v in z.items()})
  with np.load(F/'scale.npz') as v:self.mu,self.sd,self.land=v['mu'],v['sd'],v['land']
  self.train=mem('train');self.x=mem('xx')[self.train];self.A,self.T,self.B,self.wp,self.np=(mem(k) for k in ('initp','waitp','B','waitprice','newprice'));self.encoded=[self.emb(self.x,m) for m in self.net]
 @staticmethod
 def emb(x,m):
  h=x@m['W']+m['b'];v=(h/(1+np.exp(-np.clip(h,-300,300))))@m['W2']+m['b2'];return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
 def scene(self,x,kappa,near=None):
  x=np.clip((np.array(x,'f4')-self.mu)/self.sd,-8,8).astype('f4')
  if near is None:near=neighbors(x,self.x,self.land)
  w=np.mean([soft(m['temp']*(e[near]@self.emb(x,m))) for m,e in zip(self.net,self.encoded)],axis=0)
  return Belief(self,near,w,kappa)
class Belief:
 def __init__(self,bank,nr,w,k):
  self.bank=bank;self.nr=nr;self.prior=w;self.k=k;self.A=np.asarray(bank.A[nr],'f8');self.B=np.asarray(bank.B[nr],'f8');self.A/=self.A.sum(-1,keepdims=True);self.B/=self.B.sum(-1,keepdims=True);self.C=self.B[:,2:];self.mu=self.C@U;self.nn=np.zeros((3,9))
 def initial(self):
  w=self.prior;h=self.C@EYE;iv=[[info((w[:,None]*h[:,p]).T@self.A[:,d]) for p in range(3)] for d in range(4)]
  return int(np.unravel_index(np.argmax(iv),(4,3))[0]),iv
 def first(self,d,m):
  self.d=d;self.m=m;self.w=norm(self.prior*self.A[:,d,m]);n=len(self.w);self.L=np.zeros((Q,n,9))
  self.L[:WAIT,:,:6]=self.bank.T[self.nr,d,m].transpose(1,0,2);self.L[WAIT:]=self.B.transpose(1,0,2);self.L/=self.L.sum(-1,keepdims=True);ww=self.w@self.bank.wp[self.nr,d,m];self.prices=np.r_[np.repeat(ww,9),self.w@self.bank.np[self.nr]]
  self.legal=np.ones(Q,bool);self.legal[:WAIT]=m%5!=0
  for h,edge in enumerate(EDGEQ):self.legal[SW+h]=d!=edge
 def rates(self,n):
  if np.isinf(self.k):return self.C
  return (self.k*self.C+n[None,:,:])/(self.k+n.sum(-1)[None,:,None])
 def forecast(self,w,n):return np.einsum('i,ivy->vy',w,self.rates(n),optimize=False)
 def expect_confirm(self,n):
  C=self.rates(n);mu=C@U
  if np.isinf(self.k):new=mu[:,:,None]
  else:
   a=self.k+n.sum(-1);new=(a[None,:,None]*mu[:,:,None]+U)/(a+1)[None,:,None]
  return C*new
 def nominate(self,w,n):
  v=np.maximum(np.einsum('i,ivy->vy',w,self.expect_confirm(n),optimize=False),0).sum(1);m=self.forecast(w,n)@U;best=np.flatnonzero(v==v.max())
  return int(best[np.argmax(m[best])]+1),v
 def score(self):
  w=self.w;rate=self.expect_confirm(self.nn);prior,v=self.nominate(w,self.nn);base=v.max()
  weighted=self.L*w[None,:,None];raw=(weighted.transpose(0,2,1).reshape(-1,len(w))@rate.reshape(len(w),27)).reshape(Q,9,3,9)
  if np.isfinite(self.k):
   k=self.k
   for v0 in range(3):
    q=PR+v0;C=self.C[:,v0];mu=self.mu[:,v0]
    for z in range(9):
     nxt=(k*C+np.eye(9)[z])/(k+1);uf=(k*mu[:,None]+U[z]+U)/(k+2)
     raw[q,z,v0]=weighted[q,:,z]@(nxt*uf)
  after=np.maximum(raw,0).sum(-1).max(-1).sum(-1);g=np.maximum(after-base,0);value=g/np.maximum(self.prices,1);return dict(focus=prior,gain=g,ratio=value,base=base)
 def best(self,s,key,allowed=None):
  avail=self.legal.copy()
  if allowed is not None:avail &= allowed
  if not avail.any():return None
  ids=np.flatnonzero(avail);z=s[key][ids];win=ids[np.isclose(z,z.max(),atol=1e-14,rtol=1e-13)];return int(win[np.argmin(self.prices[win])])
 def question(self,q,focus):
  if q<0:raise ValueError(q)
  v=focus-1;h=self.C[:,v]@EYE;Z=self.L[q]*(self.w[:,None]);joint=h.T@Z
  if q==PR+v and np.isfinite(self.k):
   joint=(self.k*joint+(Z.sum(0)[:,None]*EYE).T)/(self.k+1)
  hz=joint.sum(1);cond=np.divide(joint,hz[:,None],out=np.zeros_like(joint),where=hz[:,None]>0)
  return dict(q=int(q),focus=int(focus),p=joint.sum(0).tolist(),h=hz.tolist(),when=cond.tolist(),tv=.5*float(abs(cond[2]-cond[0]).sum()),steps=float(self.prices[q]))
 def update(self,w,n,v,y):
  R=self.rates(n);wa=norm(w*R[:,v-1,y]);nn=n.copy();nn[v-1,y]+=1;return wa,nn
 def observe(self,q,z,mask=False,alive=False):
  if mask:return self.w.copy(),self.nn.copy()
  if q>=PR:return self.update(self.w,self.nn,q-PR+1,z)
  lik=self.L[q,:,3:6].sum(1) if alive and q<WAIT and z>=3 else self.L[q,:,z]
  return norm(self.w*lik),self.nn.copy()
 def leave(self,w,n,v):return int(v if (self.forecast(w,n)[v-1]@U)>0 else 0)

