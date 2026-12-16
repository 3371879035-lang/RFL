"""Simulator-free: conditional proposal, witness forecast and practice credit."""
import numpy as np
from learner407 import design
from history409 import rfeat
from reader410 import H,U,sym
I=np.arange(6);E=np.arange(60)
def samekeep(q,u0,s,u1,b,u2):
 # u_i is the observed paired final utility, not a predicted score.
 ts=u1+int(s==q)*u0;ns=1+int(s==q)
 if b==s:return s if ts+u2>0 else -1
 tb=u2+int(b==q)*u0;nb=1+int(b==q)
 return b if tb>0 and tb*ns>ts*nb else s if ts>0 else -1
def rule(q,o,s,y):
 ts=y+(q==s)*o;ns=1+int(q==s);bs=U[None,:]+(I[:,None]==q)*o;nb=1+(I==q).astype(int)
 keep=np.where((bs>0)&(bs*ns>ts*nb[:,None]),I[:,None],s if ts>0 else -1)
 keep[s]=np.where(ts+U>0,s,-1)
 return keep
class Context:
 def __init__(self,tr,g,opts,bank,res,head,raw,lookup):
  x=design(tr,g,opts);s=bank.scene(rfeat(tr,g),x);gap=s.v-s.v[:,s.direct,None]
  self.q=int((np.einsum('r,rqo,ra->qoa',s.w,s.p,gap,optimize=True).max(2).sum(1)+s.f@res).argmax())
  self.v,self.T,_,_=head.tables(s,x,self.q);self.sc=s;self.x=x;self.opts=np.asarray(opts,int);self.g=g
  rows=np.array([lookup[int(i)] for i in s.ids]);self.raw=raw[rows[:,None],s.align,:];self.mu=self.raw.mean(2);self.direct=int(self.v.argmax())
 def first(self,receipt):
  o=sym(receipt);return int(self.T['self'][o].argmax()),int(self.T['cross'][o].argmax())
class Question:
 def __init__(self,ct,o0,o1):
  self.ct=ct;s,c=ct.first(o0);q=ct.q;self.s=s;self.c=c;self.q=q;sc=ct.sc;w=sc.w*sc.p[:,q,sym(o0)]*sc.p[:,s,sym(o1)];w=w/w.sum();self.w=w
  self.K=K=rule(q,int(o0[1]),s,int(o1[1]));p=sc.p;mu=ct.mu;wlaw=w[:,None,None]*p;self.m=m=wlaw.sum(0)
  A=np.einsum('rbe,rb->be',wlaw,mu);S=np.einsum('rbe,r->be',wlaw,mu[:,s]);raw=(np.where(K==I[:,None],A,np.where(K==s,S,0.))).sum(1)
  self.adv=raw-raw[s]
  pos=mu>np.maximum(0.,mu[:,s,None]);self.pos=pos;self.rate=rate=w@pos;self.plus=plus=np.einsum('rbe,rb->be',wlaw,pos);minus=np.einsum('rbe,rb->be',wlaw,~pos)
  self.mi=info=np.zeros(6);nz=pos.any(0)&(~pos).any(0)
  if np.any(nz):
   p1=plus[nz]/plus[nz].sum(1,keepdims=True);p2=minus[nz]/minus[nz].sum(1,keepdims=True)
   info[nz]=np.maximum(0.,(plus[nz]*np.log(p1/m[nz])+minus[nz]*np.log(p2/m[nz])).sum(1))
  self.prob_by_case=(ct.raw>ct.raw[:,s,None,:]).mean(2);self.forecast=w@self.prob_by_case
  opt=ct.opts;x=ct.x;vis=H[sym(o0)];ans=H[sym(o1)]
  # Pair attributes do not encode an a priori sign; all columns refer only to already-public information.
  rel=np.column_stack((I!=s,I==q,I==c,opt[:,1]==opt[s,1],opt[:,2]==opt[s,2],opt[:,0]==opt[s,0],x[:,2]-x[s,2],abs(x[:,2]-x[s,2]),np.sqrt(np.mean((x[:,29:37]-x[s,29:37])**2,axis=1)),8*ct.v,8*ct.T['cross'][sym(o0)],8*ct.T['self'][sym(o0)]))
  compact=rel[:,[0,1,2,4,6,9,10]]
  def outer(z):return (compact[:,:,None]*z[None,None,:]).reshape(6,-1)
  masked=np.column_stack((x[:,:45],rel,outer(vis)))
  plain=np.column_stack((masked,outer(ans),rel[:,[0,1,2]]*(o0[1]*o1[1])))
  altmass=(m*(K==I[:,None])).sum(1);basemass=(m*(K<0)).sum(1);avg=w@mu;dev=np.sqrt(w@((mu-avg)**2))
  extra=np.column_stack((8*self.adv,rate,info,altmass,basemass,8*avg,dev,self.forecast,rate*info,altmass*avg,info*dev,(w@pos)*dev))
  self.X={tag:f-f[s] for tag,f in [('mask',masked),('plain',plain),('full',np.column_stack((plain,extra)))]}
 def promise(self,b):
  pos=self.pos[:,b];sc=self.ct.sc;out=[]
  for part in (pos,~pos):
   rr=np.flatnonzero(part)
   if len(rr)==0:out.append(None);continue
   ww=self.w[rr];mass=ww.sum();k=int(rr[ww.argmax()]);mean=ww@sc.p[rr,b]/mass;out.append(dict(mass=float(mass),root=int(sc.ids[k]),mode=int(mean.argmax()),mode_p=float(mean.max()),mean_u=float(ww@self.ct.mu[rr,b]/mass),inc_u=float(ww@self.ct.mu[rr,self.s]/mass)))
  return dict(b=int(b),s=self.s,groups=out,information=float(self.mi[b]),p_b_beats_s=float(self.forecast[b]))
 def post(self,b,obs):
  w=self.w*self.ct.sc.p[:,b,sym(obs)];w=w/w.sum();return float(w@self.pos[:,b]),float(w@self.prob_by_case[:,b])
 def score(self,W,tag):
  return self.X[tag]@W[tag]+(self.adv if tag=='full' else 0.)
 def pick(self,score):
  best=score.max();return self.s if score[self.s]==best else int(score.argmax())
def credit(case,tapes,held=None):
 # tapes[T,6,3]; held=None uses the other, never the same, tapes for the final payoff.
 z=(tapes[:,:,0]*5+tapes[:,:,1]+2)*3+tapes[:,:,2]+1;K=case.K[I[None,:],z];u=tapes[:,:,1].astype(float)
 if held is None:future=(u.sum(0)-u)/(len(u)-1)
 else:future=np.broadcast_to(held[:,:,1].mean(0),(len(u),6))
 y=np.where(K>=0,np.take_along_axis(future,np.maximum(K,0),axis=1),0.).mean(0)
 return y-y[case.s]
class Stats:
 def __init__(self):self.fields={};self.weight=0.;self.n=0
 def teach(self,h,y,weight):
  for tag,X in h.X.items():
   if tag not in self.fields:self.fields[tag]=[np.zeros((X.shape[1],X.shape[1])),np.zeros(X.shape[1])]
   M,b=self.fields[tag];M+=(weight/6)*(X.T@X);b+=(weight/6)*(X.T@(y-h.adv if tag=='full' else y))
  self.n+=1;self.weight+=weight
 def add(self,z):
  for tag,(A,b) in z.fields.items():
   if tag not in self.fields:self.fields[tag]=[A.copy(),b.copy()]
   else:self.fields[tag][0]+=A;self.fields[tag][1]+=b
  self.n+=z.n;self.weight+=z.weight
 def fit(self):return {k:np.linalg.solve(a+3*np.eye(len(b)),b) for k,(a,b) in self.fields.items()}
 def save(self,path):
  ds={'n':self.n,'weight':self.weight}
  for tag,(a,b) in self.fields.items():ds[tag+'_A']=a;ds[tag+'_b']=b
  with path.open('xb') as f:np.savez_compressed(f,**ds)
 @classmethod
 def load(cls,path):
  obj=cls()
  with np.load(path,allow_pickle=False) as f:
   obj.n=int(f['n']);obj.weight=float(f['weight']);obj.fields={k:[f[k+'_A'],f[k+'_b']] for k in ('full','plain','mask')}
  return obj

