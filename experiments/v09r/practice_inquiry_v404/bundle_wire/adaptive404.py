"""NumPy inference from visible case, receipts already paid for, and frozen learned state."""
import numpy as np
I=np.eye(4); MODES=('active','repeat','uniform','other_uniform','miss_challenge','static','yoked_scalar','solo_scalar','no_final','candidate')
def label(a,b,s):
 if a is None or b is None:return 0
 d=2+int(a>b)-int(a<b)
 return 2 if d==2 else (3 if d==s else 1)
def receipt(test,s):
 a,b,u,v=test['S'];y=np.asarray(test['Y']);return np.r_[[label(b,a,s),label(u,a,s),label(b,v,s)],y[1:]-y[0]].astype(float)
def joint(r):return float(np.all(r[:3]==3))
def state(r,rich):
 rr=I[r[:3].astype(int)].reshape(-1);return np.r_[rr if rich else np.zeros(12),joint(r) if rich else 0.,r[3:]]
def design(X,H,rich):
 n=len(X);A=np.zeros((n,16));O=np.zeros_like(A);na=np.zeros(n);no=na.copy();pos=no.copy();ownlast=no.copy()
 for k,r in H:
  s=state(r,rich);idx=np.arange(n)!=k;A[k]+=s;na[k]+=1;O[idx]+=s;no[idx]+=1;pos[idx]+=X[k,2]-X[idx,2];ownlast[:]=0;ownlast[k]=1
 A/=np.maximum(na,1)[:,None];O/=np.maximum(no,1)[:,None];pos/=np.maximum(no,1)
 # Initial public situation shared by both models, component receipts kept separate.
 # A candidate's own empirical mean is a reference; learn corrections conditional on the case.
 base=np.column_stack((A[:,12],A[:,13:16]));B=np.column_stack((X,na/2,no/2,pos,ownlast,A,O,A[:,12:13]*X[:,[2,3,5,6,7,21]],O[:,12:13]*X[:,[2,3,5,6,7,21]]))
 return B,base
def clip(pred):return np.column_stack((np.clip(pred[:,0],0,1),np.clip(pred[:,1:],-2,2)))
def qfeatures(X,B,P):
 p=P[:,0];return np.column_stack((B,p,np.full(len(p),p[0]),p-p[0],p*(1-p),np.full(len(p),p[0]*(1-p[0])),P[:,1:].max(1),np.abs(X[:,25]-X[0,25]),X[:,5]*(1-p[0]),X[:,5]*p[0]))
class Policy:
 def __init__(self,R,Q,nn,alpha,tag):
  self.R=R;self.Q=Q;self.nn=nn;self.alpha=alpha;self.tag=tag
 def read(self,X,H,rich=True):
  B,b=design(X,H,rich);return clip(b+B@self.R[int(rich)])
 def qscore(self,X,H,mode):
  kind={'active':2,'solo_scalar':1,'static':0}[mode];rich=kind==2;H=H if kind else [];B,b=design(X,H,rich);pr=clip(b+B@self.R[int(rich)]);q=qfeatures(X,B,pr);lin=q@self.Q[kind];W,T=self.nn[kind];z=lin+np.tanh(q@W)@T
  # Units are expected held joint-support improvement vs actually repeating the first candidate.
  z[0]=0.;return z
 def ask(self,X,H,mode,draw=0,draw_other=0):
  if mode=='repeat':return 0
  if mode=='uniform':return int(draw)
  if mode=='other_uniform':return int(draw_other)
  if mode=='miss_challenge':return (1 if len(X)>1 and not joint(H[0][1]) else 0)
  return int(np.argmax(self.qscore(X,H,mode)))
 def decide(self,X,H,rich=True):
  pr=self.read(X,H,rich);done=list(dict.fromkeys(k for k,_ in H));k=max(done,key=lambda i:pr[i,0]);p=1+int(np.argmax(pr[k,1:]));return k,p,float(pr[k,p]),pr
 def keep(self,mu,change,p,rich,read=True):
  val=mu+(self.alpha[int(rich)] if read else 0.)*(change-mu);return (p if val>0 else 0),float(val)
class Acc:
 def __init__(self,d,o):
  self.A=np.eye(d)*4;self.b=np.zeros((d,o));self.roots=0;self.rows=0;self.mass=0.
 def add(self,x,y):
  # One unit per root, not per candidate or disturbance.
  w=1./len(x);self.A+=(x.T@x)*w;self.b+=(x.T@y)*w;self.roots+=1;self.rows+=len(x);self.mass+=w*len(x)
 def fit(self):return np.linalg.solve(self.A,self.b)
def target_future(f):
 return np.stack([np.r_[np.mean([joint(y) for y in v]),np.mean(v[:,3:],axis=0)] for v in f])
def same_read(R,X,H,rich):
 B,b=design(X,H,rich);return clip(b+B@R[int(rich)])
def decide_k(pr,k):
 return k if pr[k,0]>pr[0,0] else 0
class Learn:
 def __init__(self,seed,base_alpha):
  X=np.zeros((1,68));B,_=design(X,[],True);d=B.shape[1];g=qfeatures(X,B,np.zeros((1,4))).shape[1];self.ra=[Acc(d,4) for _ in range(2)];self.qa=[Acc(g,1) for _ in range(3)]
  self.seq=np.random.default_rng(seed);self.buf=[[] for _ in range(3)];self.net=[(self.seq.normal(0,.09,(g,32)),np.zeros((32,1))) for _ in range(3)]
  self.acal=np.column_stack((np.ones(2)*8,np.array(base_alpha)*8));self.grad=0;self.qroot=0
 def add_reader(self,X,r1,r2,Y):
  H=[(0,r1[0])];hist=[[],H,*[H+[(k,s)] for k,s in enumerate(r2)]]
  for rich in (0,1):
   xy=[design(X,h,rich) for h in hist];b=np.concatenate([v[0] for v in xy]);target=np.concatenate([Y-v[1] for v in xy]);self.ra[rich].add(b,target)
 def add_value(self,X,r1,r2,Y,reader):
  H=[(0,r1[0])];n=len(X)
  if n<2:return
  T=[]
  for rich in (False,True):
   selected=[decide_k(same_read(reader,X,H+[(k,z)],rich),k) for k,z in enumerate(r2)];v=Y[selected,0];T.append((v-v[0])[:,None])
  for kind in range(3):
   rich=kind==2;B,b=design(X,H if kind else [],rich);pr=clip(b+B@reader[int(rich)]);F=qfeatures(X,B,pr)
   y=T[0] if kind==1 else T[1];self.qa[kind].add(F,y);self.buf[kind].append((F.astype('f'),y.astype('f')))
  self.qroot+=1
 def calibrate(self,rich,mu,d,truth):
  v=d-mu;self.acal[int(rich)]+=[v*v,v*(truth-mu)]
 def fit(self,tag,steps):
  R=[a.fit() for a in self.ra];Q=[a.fit() for a in self.qa]
  for k in range(3):
   pool=self.buf[k]
   if not pool:continue
   W,T=self.net[k]
   for _ in range(steps):
    ids=self.seq.integers(len(pool),size=64);xy=[pool[u] for u in ids];xx=np.concatenate([t[0] for t in xy]);yy=np.concatenate([t[1] for t in xy]);mass=np.concatenate([np.full(len(t[1]),1/(len(t[1])*len(xy))) for t in xy])[:,None]
    z=np.tanh(xx@W);dx=(xx@Q[k]+z@T-yy)*mass;gW=xx.T@((dx@T.T)*(1-z*z));T-=.025*(z.T@dx+.001*T);W-=.025*(gW+.001*W);self.grad+=1
  return Policy(R,[o[:,0].copy() for o in Q],[(w.copy(),t[:,0].copy()) for w,t in self.net],self.acal[:,1]/self.acal[:,0],tag)
