"""Direct intervention effect with three-class auxiliaries, estimated from paired continuations."""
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
 x,y,id=xy(rows)
 center=x.mean(0);sd=x.std(0).clip(.02)
 X=np.c_[np.ones(len(x)),((x-center)/sd).clip(-4,4)]
 rng=np.random.default_rng(482);bags=[];tuning=[]
 def solve(W,t):
  R=np.eye(X.shape[1])*160;R[0,0]=64
  return np.linalg.solve((X.T*W)@X+R,X.T@t)
 for _ in range(48):
  w=np.bincount(rng.integers(1024,size=1024),minlength=1024)[id]
  yb=y[np.arange(len(y))[:,None],rng.integers(8,size=(1024,8))[id]]
  cls=[yb[:,:,0]==j for j in (1,-1,0)]
  def model(q):
   return np.array([solve(q,q*c.mean(1)) for c in cls]+[solve(q*c.mean(1),q*(c*yb[:,:,k]).mean(1)) for k in (1,2) for c in cls]+[solve(q,q*yb[:,:,j].mean(1)) for j in (1,2)])
  bags.append(model(w))
  z=np.empty((len(x),11))
  for fold in range(4):
   test=id//256==fold
   z[test]=X[test]@model(w*(~test)).T
  r,e=z[:,9:].T;params=[]
  # Each contrast and its sign reversal have equal mass. Ridge prior centered at identity.
  for j,pred in enumerate([r,e],1):
   slope=(.2+(w*pred)@yb[:,:,j].mean(1))/(.2+(w*pred)@pred)
   params.append([0.,slope])
  tuning.append(params)
 return dict(B=np.array(bags).tolist(),center=center.tolist(),sd=sd.tolist(),cal=tuning,fit=len(x),held=len(x),folds=4,classes=[int((y[:,:,0]==j).sum()) for j in (1,-1,0)])
def arrays(d):return {k:np.asarray(v) if k in ('B','center','sd','cal') else v for k,v in d.items()}
def predict_net(d,x):
 z=d['B']@np.r_[1.,np.clip((x-d['center'])/d['sd'],-4,4)]
 p,_,_=mixture(z);f,e=z[:,9:].T;c=d['cal']
 f=c[:,0,0]+f*c[:,0,1];e=c[:,1,0]+e*c[:,1,1]
 # Only expected remaining failure savings drives the purchase; escape is an independent endpoint.
 joint=f
 return [float(f.mean()),float(f.std()),float(joint.mean()),float(e.mean()),float(e.std()),*p.mean(0).tolist(),*z[:,3:9].mean(0).tolist(),float(joint.std()),float((joint>0).mean())]
if __name__=='__main__':
 from world482 import read,put
 g=fit(read('fork.json'));put('direct.json',g);print(g['classes'],np.mean(g['cal'],axis=0))
