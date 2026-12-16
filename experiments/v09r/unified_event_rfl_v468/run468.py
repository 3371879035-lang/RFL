from dev468 import *
from scipy.optimize import minimize
import sys
FILES=['PROTOCOL.md','DEV.md','METHOD.md','native468.py','agent468.py','training468.py','loop468.py','dev468.py','run468.py']
def lock(name,files,**kw):write(name,dict(ns=time.time_ns(),files={str(p):sha(p) for p in files},**kw))
def verify(name):
 for p,h in read(name)['files'].items():assert h==sha(p),p
def timed():
 for env in (0,1):
  gate=overview(env,read(f'dev0_{env}.json'));assert gate==read(f'gate0_{env}.json') and gate['pass'] and len(read(f'wiring{env}.json'))==4
 legacy=set()
 for mod in tuple(sys.modules.values()):
  p=getattr(mod,'__file__',None)
  if p:
   path=Path(p).resolve()
   if D.parents[2] in path.parents and D not in path.parents and path.suffix=='.py' and path.is_file():legacy.add(os.path.relpath(path,D))
 lock('pretrain.json',FILES+sorted(legacy)+[str(f.relative_to(D)) for f in (D/'maps').iterdir()]+[p.name for p in D.iterdir() if p.name.startswith(('warm','gate','wiring','dev0'))],roots={e:{s:[roots(s,e).start,roots(s,e).stop-1] for s in SPLITS} for e in (0,1)},dev_positive_wall_verified_root=2030000000000022)
 for env in (0,1):
  verify('pretrain.json');train(env,'final',list(roots('fit',env)),600,'warm')
def worker(arg):
 global NETS,DATA
 task,e,r=arg
 if task in ('cal','mech','speed') and 'NETS' not in globals():NETS=[loadnet(f'final_{e}_{role}.pt') for role in ('rfl','ordinary')]
 if task=='cal':
  c=scen(e,r,0,0);v=compact(roll(c,0));p=question(NETS[0],'rfl',e,v,mem0());return dict(root=r,pre=p,ys=[roll(c,t,P(p['pg']))['y'] for t in (5000,5001,5002,5003)])
 if task in ('mech','speed'):
  a=read(f'calibration{e}.json')['coef'];return suite(e,r,NETS[0],a) if task=='mech' else learnstream(e,r,NETS,a)
 x=DATA[r];return grade_mech(e,x) if task=='mg' else grade_speed(e,x)
def initializer(path):
 global DATA
 if path:DATA={x['root']:x for x in read(path)}
def gather(task,e,s,file=None):
 with ProcessPoolExecutor(max_workers=6,initializer=initializer,initargs=(file,)) as ex:return list(ex.map(worker,[(task,e,r) for r in roots(s,e)],chunksize=2))
def calibrate():
 verify('pretrain.json')
 for e in (0,1):
  assert read(f'final_{e}.json')['seconds']>=600;data=gather('cal',e,'cal');write(f'cal_raw{e}.json',data)
  x=np.array([p['pre']['logits'] for p in data]);y=np.array([p['ys'] for p in data]).mean(1);co=[]
  for l,t in zip(x.T,y.T):
   def loss(w):
    u=w[0]+w[1]*l;return np.mean(np.logaddexp(0,u)-t*u)+.0005*((w[1]-1)**2+w[0]**2)
   fit=minimize(loss,[0.,1.],bounds=[(-15,15),(0,5)]);assert np.isfinite(fit.fun);co.append(fit.x.tolist())
  write(f'calibration{e}.json',dict(coef=co,freq=((1+4*y.sum(0))/(2+4*len(y))).tolist()))
 lock('lock.json',['pretrain.json','audit468.py']+[p.name for p in D.iterdir() if p.name.startswith(('mid','final','calibration','cal_raw'))])
def blind():
 verify('pretrain.json');verify('lock.json')
 names=[]
 for e in (0,1):
  for task,s in [('mech','mechanism'),('speed','speed')]:
   name=f'{task}{e}_commit.json';write(name,gather(task,e,s));names.append(name)
 lock('seal.json',['lock.json']+names);verify('seal.json');lock('open.json',['seal.json'])
 names=[]
 for e in (0,1):
  for task,s in [('mech','mechanism'),('speed','speed')]:
   name=f'{task}{e}_grades.json';write(name,gather('mg' if task=='mech' else 'sg',e,s,f'{task}{e}_commit.json'));names.append(name)
 lock('finish.json',['open.json']+names)
if __name__=='__main__':{'timed':timed,'calibrate':calibrate,'blind':blind}[sys.argv[1]]()

