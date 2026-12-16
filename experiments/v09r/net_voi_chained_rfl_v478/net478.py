"""Direct net loss model: group bootstrap over paired streams; honest affine calibration."""
import numpy as np
def xy(rows):
 x=[];y=[];idx=[]
 for i,r in enumerate(rows):
  for b in r['pairs']:
   x.append(b['x']);y.append(b['now']-b['ask']);idx.append(i)
 return np.array(x),np.array(y),np.asarray(idx)
def fit(rows):
 split=len(rows)*3//4;a,b=rows[:split],rows[split:];x,y,idx=xy(a);u,v,_=xy(b)
 center=x.mean(0);sd=x.std(0).clip(.015);X=np.c_[np.ones(len(y)),((x-center)/sd).clip(-5,5)]
 rng=np.random.default_rng(478);coef=[]
 for _ in range(48):
  w=np.bincount(rng.integers(len(a),size=len(a)),minlength=len(a))[idx]
  ridge=np.eye(X.shape[1])*len(y)*.15;ridge[0,0]=.01
  coef.append(np.linalg.solve((X.T*w)@X+ridge,X.T@(w*y)))
 B=np.array(coef);raw=np.c_[np.ones(len(u)),((u-center)/sd).clip(-5,5)]@B.T
 mu=raw.mean(1);s=raw.std(1);slope=float(np.clip((mu-mu.mean())@(v-v.mean())/((mu-mu.mean())@(mu-mu.mean())+1),0,2))
 # Two calibrated intercepts: one-slot and compound policies have different prediction errors.
 # regularise each stratum toward its own train average by half the calibration support.
 offset=[];err=[]
 for k in (0,1):
  tr=x[:,11]==k;ca=u[:,11]==k
  initial=y[tr].mean()-slope*np.mean(np.c_[np.ones(len(y)),((x-center)/sd).clip(-5,5)][tr]@B.T)
  res=v[ca]-slope*mu[ca];offset.append(float((2*res.mean()+initial)/3))
  err.append(float(res.std()/np.sqrt(len(res))))
 cal=np.take(offset,u[:,11].astype(int))+slope*mu
 total=np.hypot(slope*s,np.take(err,u[:,11].astype(int)))
 grid=[.25,.5,1.,1.5,2.]
 benefits=[float(np.mean(v*(cal>k*total))) for k in grid]
 return dict(center=center.tolist(),sd=sd.tolist(),B=B.tolist(),err=err,offset=offset,slope=slope,beta=grid[int(np.argmax(benefits))],grid=benefits,n=[len(y),len(v)])
def arrays(d):return {k:np.asarray(v) if k in ('B','center','sd') else v for k,v in d.items()}
def predict_net(d,x):
 raw=d['B']@np.r_[1.,np.clip((np.asarray(x)-d['center'])/d['sd'],-5,5)]
 j=int(x[11]);mean=d['offset'][j]+d['slope']*raw.mean();unc=np.hypot(d['slope']*raw.std(),d['err'][j])
 return [float(mean),float(unc),float(mean-d['beta']*unc)]
