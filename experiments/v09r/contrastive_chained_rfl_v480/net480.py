"""Three-class consequences of practice, estimated from paired continuations."""
import numpy as np
def xy(rows):
 X=[];Y=[];ID=[]
 for i,z in enumerate(rows):
  for b in z['pairs']:
   sims=[]
   for a,p in zip(b['now'],b['ask']):
    delta=(sum(k for n,k in p['grade'])-sum(k for n,k in a['grade']))/4.
    fail=sum(k==0 for n,k in a['trace'])-sum(k==0 for n,k in p['trace'])
    sims.append([int(np.sign(delta)),fail,delta])
   X.append(b['x']);Y.append(sims);ID.append(i)
 return np.array(X),np.asarray(Y),np.array(ID)
def mixture(z):
 p=np.maximum(z[...,:3],0);p=p/np.maximum(p.sum(-1,keepdims=True),1e-12)
 return p,(p*z[...,3:6]).sum(-1),(p*z[...,6:9]).sum(-1)
def fit(rows):
 train=rows[:384];x,y,id=xy(train);u,v,_=xy(rows[384:])
 center=x.mean(0);sd=x.std(0).clip(.02)
 def design(x):return np.c_[np.ones(len(x)),((x-center)/sd).clip(-4,4)]
 X=design(x);rng=np.random.default_rng(480)
 def solve(W,t):
  R=np.eye(X.shape[1])*18;R[0,0]=.01
  return np.linalg.solve((X.T*W)@X+R,X.T@t)
 bags=[]
 for _ in range(40):
  w=np.bincount(rng.integers(len(train),size=len(train)),minlength=len(train))[id]
  cls=[y[:,:,0]==j for j in (1,-1,0)]
  bags.append([solve(w,w*c.mean(1)) for c in cls]+[solve(w*c.mean(1),w*(c*y[:,:,k]).mean(1)) for k in (1,2) for c in cls])
 b=np.array(bags);z=design(u)@b.reshape(-1,X.shape[1]).T
 p,r,e=mixture(z.reshape(len(u),-1,9))
 # affine recalibration of both outcomes without a hard-coded penalty on a class of actions
 cal=[]
 for j,pred in enumerate([r,e],1):
  A=np.c_[np.ones(len(u)),pred.mean(1)]
  slope=np.linalg.solve(A.T@A+np.diag([12,.2]),A.T@v[:,:,j].mean(1))
  slope[1]=max(0,slope[1]);cal.append(slope.tolist())
 return dict(B=b.tolist(),center=center.tolist(),sd=sd.tolist(),cal=cal,fit=len(x),held=len(u),classes=[int((y[:,:,0]==j).sum()) for j in (1,-1,0)])
def arrays(d):return {k:np.asarray(v) if k in ('B','center','sd') else v for k,v in d.items()}
def predict_net(d,x):
 z=d['B']@np.r_[1.,np.clip((x-d['center'])/d['sd'],-4,4)]
 p,f,e=mixture(z);(a,b),(c,k)=d['cal'];f=a+b*f;e=c+k*e
 mu=f.mean();se=f.std()
 # one-bootstrap-SE escape safeguard; reliability shrinks only for epistemic dispersion
 gain=mu*max(0,1-se**2/(mu**2+1e-15)) if e.mean()+e.std()>=0 else min(mu,0.)
 return [float(mu),float(se),float(gain),float(e.mean()),float(e.std()),*p.mean(0).tolist(),*z[:,3:].mean(0).tolist()]
if __name__=='__main__':
 from world480 import read,put
 g=fit(read('fork.json'));put('direct.json',g);print({k:v for k,v in g.items() if k not in ['B','center','sd']})
