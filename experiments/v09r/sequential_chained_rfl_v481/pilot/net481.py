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
 train=rows[:384];x,y,id=xy(train);u,v,gid=xy(rows[384:])
 center=x.mean(0);sd=x.std(0).clip(.02)
 def design(x):return np.c_[np.ones(len(x)),((x-center)/sd).clip(-4,4)]
 X=design(x);rng=np.random.default_rng(481)
 def solve(W,t):
  R=np.eye(X.shape[1])*18;R[0,0]=.01
  return np.linalg.solve((X.T*W)@X+R,X.T@t)
 U=design(u);bags=[];tuning=[]
 # Cluster resampling plus matched tape resampling within both disjoint splits.
 for _ in range(48):
  w=np.bincount(rng.integers(len(train),size=len(train)),minlength=len(train))[id]
  yb=y[np.arange(len(y))[:,None],rng.integers(8,size=(384,8))[id]]
  cls=[yb[:,:,0]==j for j in (1,-1,0)]
  b=np.array([solve(w,w*c.mean(1)) for c in cls]+[solve(w*c.mean(1),w*(c*yb[:,:,k]).mean(1)) for k in (1,2) for c in cls])
  bags.append(b)
  vw=np.bincount(rng.integers(128,size=128),minlength=128)[gid]
  vb=v[np.arange(len(v))[:,None],rng.integers(8,size=(128,8))[gid]]
  _,r,e=mixture(U@b.T);params=[]
  for j,pred in enumerate([r,e],1):
   A=np.c_[np.ones(len(u)),pred]
   slope=np.linalg.solve((A.T*vw)@A+np.diag([.01,.2]),(A.T*vw)@vb[:,:,j].mean(1))
   params.append(slope.tolist())
  tuning.append(params)
 return dict(B=np.array(bags).tolist(),center=center.tolist(),sd=sd.tolist(),cal=tuning,fit=len(x),held=len(u),classes=[int((y[:,:,0]==j).sum()) for j in (1,-1,0)])
def arrays(d):return {k:np.asarray(v) if k in ('B','center','sd','cal') else v for k,v in d.items()}
def predict_net(d,x):
 z=d['B']@np.r_[1.,np.clip((x-d['center'])/d['sd'],-4,4)]
 p,f,e=mixture(z);c=d['cal']
 f=c[:,0,0]+f*c[:,0,1];e=c[:,1,0]+e*c[:,1,1]
 # Utility in failure equivalents: remaining online budget + one independent terminal deployment
 joint=f+e
 return [float(f.mean()),float(f.std()),float(joint.mean()),float(e.mean()),float(e.std()),*p.mean(0).tolist(),*z[:,3:].mean(0).tolist(),float(joint.std()),float((joint>0).mean())]
if __name__=='__main__':
 from world481 import read,put
 g=fit(read('fork.json'));put('direct.json',g);print(g['classes'],np.mean(g['cal'],axis=0))
