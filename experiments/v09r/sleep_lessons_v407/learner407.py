"""No simulator. Two outcome hypotheses, temporary student and a teacher learned on later factual exams."""
import numpy as np
E4=np.eye(4)
def effect(B,E,R,g,x):
 t,a,b=x
 pre=B['tr'];post=E['tr']; n0,n1=len(pre),len(post)
 if t>=len(B['sub']) or B['sub'][t]!=a:c=0
 elif any((i>=n0)!=(i>=n1) or (i<n0 and i<n1 and pre[i][0][1:9]!=post[i][0][1:9]) for i in range(t+1,t+4)):c=3
 elif any(pre[i][2]!=post[i][2] for i in range(t,min(t+3,n0,n1))):c=2
 else:c=1
 def outcome(bit):
  lost=bool(R['bit']&~bit)
  return int(bool((bit&~R['bit'])&g) and not lost)-int(lost),int(bool(bit&g))
 q0,p0=outcome(B['bit']);q1,p1=outcome(E['bit'])
 return [c,q1-q0,p1-p0]
def design(tr,g,opts):
 o=np.asarray([v[0][:9] for v in tr],float);ab=np.asarray(opts,int);t,a,b=ab.T
 aa=E4[a];bb=E4[b];n=len(tr)
 z=np.column_stack((np.ones(len(t)),np.full(len(t),float(g!=1)),t/max(1,n-1),t/16,np.full(len(t),n/20),aa,bb,
             (aa[:,:,None]*bb[:,None,:]).reshape(len(t),-1),np.tanh(o[t,1:]/4),np.tanh((o[t]-o[t-1])[:,1:]/3)))
 return np.column_stack((z,np.tanh(z@PROJ)))
PROJ=np.random.default_rng(40719).normal(0,.47,(45,36))
def flatten(pair):
 return np.concatenate([np.r_[E4[int(c)],u,g] for c,u,g in pair])
def warm(X,Y):
 return np.linalg.solve(4*np.eye(X.shape[1])+X.T@X,X.T@Y)
def adapted(W,X,Y):
 return W+X.T@np.linalg.solve(5*np.eye(len(X))+X@X.T,Y-X@W)
def model(W,x):
 h=(x@W).reshape(-1,2,6);p=np.maximum(h[:,:,:4],0)+.025;p/=p.sum(axis=-1,keepdims=True)
 return p,h[:,:,4]
def question(p):
 r=p[:-1];m=r.mean(axis=1)
 return int(np.argmax((r*np.log(r/m[:,None,:])).sum(axis=(1,2))*.5))
def after(p,v,q,obs):
 d=p[q,:,int(obs[0])];w=float(d[0]/d.sum());mix=np.array([w,1-w])
 mu=v[:-1]@mix;mu[q]=.5*(mu[q]+obs[1])
 return w,(p[-1].T@mix),int(np.argmax(mu)),int(np.argmax(v[:-1].mean(1)))
def brier(pr,truth):
 return float(np.mean(np.sum((np.asarray(pr)-E4[np.asarray(truth,int)])**2,axis=1)))
def courses(W,X,Y,perms):
 Ws=[W,adapted(W,X,Y)];ff=[];simple=[]
 residual=Y-X@W
 for perm in perms:
  l,r=np.asarray(perm).reshape(8,2).T
  def changes(Q):return np.vstack(((Q[l]+Q[r])*.5,(Q[l]-Q[r])*np.sqrt(.75)))
  Ws.append(adapted(W,changes(X),changes(Y)))
  dist=np.sqrt(np.mean((X[l]-X[r])**2,axis=1));dy=(Y[l]-Y[r]).reshape(8,2,6);dr=(residual[l]-residual[r]).reshape(8,2,6)
  vec=np.column_stack((dist,(X[l,1]==X[r,1]),np.all(X[l,5:9]==X[r,5:9],axis=1),np.all(X[l,9:13]==X[r,9:13],axis=1),
     (dy[:,:,:4]**2).sum(2)/2,abs(dy[:,:,4]),abs(dy[:,:,5]),np.sqrt((dr**2).mean(axis=2)),abs(X[l,2]-X[r,2])))
  exposure=np.exp(-2*dist);s=float(np.mean(exposure*(dy[:,:,:4]**2).sum(axis=(1,2))/4))
  f=np.r_[vec.mean(0),(vec*exposure[:,None]).mean(0),vec.std(0),s];ff.append(f);simple.append(s)
 ff=np.stack(ff);return Ws,(ff-ff.mean(0))*8,np.asarray(simple)
class Teacher:
 def __init__(self,d):
  self.A=np.eye(d)*8;self.B=np.zeros(d);self.w=self.B.copy();self.n=0
 def score(self,f):return f@self.w
 def add_wave(self,f,y):
  if len(y):
   x=np.stack(f);self.A+=x.T@x;self.B+=x.T@np.array(y);self.n+=len(y);self.w=np.linalg.solve(self.A,self.B)

