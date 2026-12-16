"""Predict change probability, continuation benefit under change/retention,
and incremental first failure. Only group bootstrap epistemic dispersion enters shrinkage."""
import numpy as np
def xy(rows):
 X=[];Y=[];ID=[]
 for i,z in enumerate(rows):
  for b in z['pairs']:
   sims=[]
   for a,p in zip(b['now'],b['ask']):
    diff=lambda k:sum(w[1]==0 for w in a['trace'][k:])-sum(w[1]==0 for w in p['trace'][k:])
    sims.append([float(a['final']!=p['final']),diff(1),diff(0)-diff(1),diff(0)])
   X.append(b['x']);Y.append(sims);ID.append(i)
 return np.array(X),np.asarray(Y),np.array(ID)
def fit(rows):
 train=rows[:384];x,y,id=xy(train);u,v,_=xy(rows[384:])
 center=x.mean(0);sd=x.std(0).clip(.02)
 def design(x):return np.c_[np.ones(len(x)),((x-center)/sd).clip(-4,4)]
 X=design(x);rng=np.random.default_rng(479)
 w=y[:,:,0];d=y[:,:,1];c=y[:,:,2].mean(1)
 def solve(W,t):
  R=np.eye(X.shape[1])*25;R[0,0]=.01
  return np.linalg.solve((X.T*W)@X+R,X.T@t)
 bags=[]
 for _ in range(40):
  a=np.bincount(rng.integers(len(train),size=len(train)),minlength=len(train))[id]
  pc=w.mean(1)
  bags.append([solve(a,a*pc),solve(a*pc,a*(w*d).mean(1)),solve(a*(1-pc),a*((1-w)*d).mean(1)),solve(a,a*c)])
 b=np.array(bags);z=design(u)@b.reshape(-1,X.shape[1]).T;z=z.reshape(len(u),-1,4)
 p=z[:,:,0].clip(0,1);m=(p*z[:,:,1]+(1-p)*z[:,:,2]+z[:,:,3]).mean(1)
 t=v[:,:,3].mean(1)
 # Shrink and calibrate over independent streams, never optimise purchases on validation.
 A=np.c_[np.ones(len(m)),m,u[:,11]]
 a=np.linalg.solve(A.T@A+np.diag([8,.25,15]),A.T@t);a[1]=max(0,a[1])
 return dict(B=b.tolist(),center=center.tolist(),sd=sd.tolist(),cal=a.tolist(),fit=len(x),held=len(u),within=float(y[:,:,3].var(1,ddof=1).mean()),between=float(y[:,:,3].mean(1).var(ddof=1)))
def arrays(d):return {k:np.asarray(v) if k in ('B','center','sd') else v for k,v in d.items()}
def predict_net(d,x):
 z=d['B']@np.r_[1.,np.clip((x-d['center'])/d['sd'],-4,4)]
 p=z[:,0].clip(0,1);a,b,c=d['cal'];raw=a+b*(p*z[:,1]+(1-p)*z[:,2]+z[:,3])+c*x[11]
 mu=raw.mean();se=raw.std()
 # Positive-part reliability factor: estimate signal variance after subtracting estimation noise
 gain=mu*max(0,1-se**2/(mu**2+1e-15))
 return [float(mu),float(se),float(gain),float(p.mean()),*z[:,1:].mean(0).tolist()]
if __name__=='__main__':
 from world479 import read,put
 g=fit(read('fork.json'));put('direct.json',g);print({k:v for k,v in g.items() if k not in ['B','center','sd']})