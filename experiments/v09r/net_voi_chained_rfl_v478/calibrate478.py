from loop478 import *
classes=['deploy','probe','transfer','once']
def stream(r,cal):
 return dict(r=r,arms=[flow(r,role,cal[role]) for role in roles])
def flow(r,role,g):
 m=blank()
 return [policy(context(r,j,int(j>=4)),role,m,g,visits=7-j) for j in range(8)]
def calibration_job(arg):
 r,g=arg;u=stream(r,g)
 return dict(r=r,arms=[[{k:l[k] for k in ('cl','raw','prob','y','k','left','n')} for b in a for l in b['log'] if l['k'] not in ('entry','review') and l['left']>=256] for a in u['arms']],costs=[sum(l['n'] for b in arm for l in b['log']) for arm in u['arms']])
def fit_cal(rows):
 from scipy.optimize import minimize
 result={}
 for i,role in enumerate(roles):
  z=[l for r in rows for l in r['arms'][i]];x=np.array([l['raw'] for l in z]).clip(.0001,.9999);x=np.log(x/(1-x))
  idx=np.array([classes.index(l['cl']) for l in z]);y=np.array([l['y'][2] for l in z])
  def obj(w):
   a,b=w[:2];v=a+b*x+w[2:][idx]
   return np.sum(np.logaddexp(0,v)-v*y)+2*(a*a+(b-1)**2)+8*w[2:]@w[2:]
  w=minimize(obj,[0.,1.,0.,0.,0.,0.],bounds=[(-3,3),(.25,2)]+[(-2,2)]*4).x
  result[role]={k:[float(w[0]+w[2+j]),float(w[1])] for j,k in enumerate(classes)}
 return result
if __name__=='__main__':
 if '--pilot' in sys.argv:os.environ['V478_PILOT']='yes'
 worker=ProcessPoolExecutor(14);g=dict.fromkeys(roles);pre='--pilot' in sys.argv;rs=list(roots('precal' if pre else 'cal'));train=[]
 for j in range(3):
  z=list(worker.map(calibration_job,[(r,g) for r in rs[96*j:96*(j+1)]]))
  put(('cal' if pre else 'live')+str(j)+'.json',z)
  if j<2:
   train+=z;g=fit_cal(train);put((['initial.json','cal.json'] if pre else ['linear0.json','linear.json'])[j],g)
  print('cal',j,time.ctime(),flush=True)
