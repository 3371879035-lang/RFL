from loop491 import *
classes=['deploy','probe','transfer','once']
def stream(r,cal):
 return dict(r=r,arms=[flow(r,role,cal[role]) for role in roles])
def flow(r,role,g):
 m=blank()
 return [policy(context(r,j,int(j>=4)),role,m,g,visits=7-j) for j in range(8)]
def calibration_job(arg):
 r,g=arg;u=stream(r,g)
 return dict(r=r,arms=[[{k:l[k] for k in ('cl','raw','prob','y','k','left','n')} for b in a for l in b['log'] if l['k'] not in ('entry','review','verify') and l['left']>=256] for a in u['arms']],costs=[sum(l['n'] for b in arm for l in b['log']) for arm in u['arms']])
def fit_cal(rows):
 from scipy.optimize import minimize
 result={}
 for i,role in enumerate(roles):
  z=[l for r in rows for l in r['arms'][i]];x=np.array([l['raw'] for l in z]).clip(.0001,.9999);x=np.log(x/(1-x))
  idx=np.array([classes.index(l['cl']) for l in z]);y=np.array([l['y'][2] for l in z])
  result[role]={}
  for k,label in enumerate(classes):
   use=idx==k;X=np.c_[np.ones(use.sum()),np.minimum(x[use],0),np.maximum(x[use],0)];v=y[use]
   # Per-use slope, shrink toward the unmodified forecast. Brier is the target.
   def obj(w):
    p=sig(X@w);d=p-v
    prior=w-[0,1,1];delta=w[1]-w[2]
    return d@d+3*(prior@prior)+2*delta**2,2*X.T@(d*p*(1-p))+6*prior+4*delta*np.array([0,1,-1])
   result[role][label]=minimize(obj,[0.,1.,1.],jac=True,bounds=[(-3,3),(.25,2),(.25,2)],options={'ftol':1e-13}).x.tolist()
 return result
if __name__=='__main__':
 worker=ProcessPoolExecutor(11);g=None;rs=list(roots('cal'));train=[]
 for j in range(3):
  z=list(worker.map(calibration_job,[(r,g or dict.fromkeys(roles)) for r in rs[[0,96,576][j]:[96,576,960][j]]]))
  put('live'+str(j)+'.json',z)
  if j<2:
   train+=z;g=fit_cal(train);put(['linear0.json','linear.json'][j],g)
  print('cal',j,time.ctime(),flush=True)
