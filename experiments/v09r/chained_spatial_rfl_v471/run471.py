from dev471 import *
from scipy.optimize import minimize
import sys
CORE=['world471.py','brain471.py','spatial471.py','fit471.py','loop471.py','dev471.py','voi471.py','run471.py','METHOD.md','PROTOCOL.md']
def lock(f,files,**kw):put(f,dict(ns=time.time_ns(),files={str(p):sha(p) for p in files},**kw))
def verify(f):
 for p,h in read(f)['files'].items():assert sha(p)==h,p
def ready(i,tag):
 from audit471 import dev_rebuild
 return dev_rebuild(tag)['passed']
def timed(i,tag):
 assert ready(i,tag)
 legacy=set()
 for mod in tuple(sys.modules.values()):
  f=getattr(mod,'__file__',None)
  if f:
   path=Path(f).resolve()
   if D.parents[2] in path.parents and D not in path.parents and path.suffix=='.py' and path.is_file():legacy.add(os.path.relpath(path,D))
 files=[p.name for p in D.iterdir() if p.name.startswith(('warm','short','devstat','attempt','revision','wire')) or p.name.startswith('dev') and p.suffix=='.json'];maps=[os.path.relpath(f,D) for f in (N.D/'maps').iterdir()]
 lock('lock.json',sorted(set(CORE+files+sorted(legacy)+maps+[p.name for p in D.iterdir() if p.suffix in ('.py','.md','.json','.pt') and p.name not in ('README.md','RESULTS.json')] )),panel=i,tag=tag,splits=splits,voi_blocks=[2380,2381,2382,2390,2391]);train('final',list(roots('fit')),900,tag)
def init(path):
 global DATA
 if path:DATA={x['root']:x for x in read(path)}
def worker_run(arg):
 global nets,DATA
 op,r=arg
 if op in ('cal','mech','speed') and 'nets' not in globals():nets=[load('final_'+s+'.pt') for s in ('rfl','ordinary')]
 if op=='cal':
  c=context(r);st=begin(c,nets[0],'rfl',mem0());return dict(root=r,pre=st['pre'],ys=[f['y'] for f in four(c,st['pre']['p'],5000)])
 if op in ('mech','speed'):
  ca=read('cal.json')['coef'];ga=read('final_gate.json');return mech(r,nets[0],ga[0],ca) if op=='mech' else speed(r,nets,ga,ca)
 x=DATA[r];return grade_mech(x) if op=='mg' else grade_speed(x)
def gather(op,k,path=None):
 with ProcessPoolExecutor(max_workers=6,initializer=init,initargs=(path,)) as ex:return list(ex.map(worker_run,[(op,r) for r in roots(k)],chunksize=2))
def calibrate():
 verify('lock.json');assert read('final_fit.json')['seconds']>=900;fit_gate('final',2390,0,256)
 raw=gather('cal','cal');put('cal_raw.json',raw);x=np.array([z['pre']['logit'] for z in raw]);y=np.array([z['ys'] for z in raw]).mean(1);co=[]
 for l,t in zip(x.T,y.T):
  def loss(w):
   u=w[0]+w[1]*l;return (np.logaddexp(0,u)-t*u).mean()+.0005*(w[0]**2+(w[1]-1)**2)
  co.append(minimize(loss,[0.,1.],bounds=[(-15,15),(0,5)]).x.tolist())
 put('cal.json',dict(coef=co,freq=((1+4*y.sum(0))/(2+4*len(y))).tolist()));lock('models_lock.json',['lock.json','audit471.py','cal.json','cal_raw.json']+[x.name for x in D.iterdir() if x.name.startswith(('mid_','final_'))])
def blind():
 verify('lock.json');verify('models_lock.json')
 for k in ('mech','speed'):put(k+'_commit.json',gather(k,k))
 lock('seal.json',['models_lock.json','mech_commit.json','speed_commit.json']);verify('seal.json');lock('open.json',['seal.json'])
 for k,op in [('mech','mg'),('speed','sg')]:put(k+'_grades.json',gather(op,k,k+'_commit.json'))
 lock('finish.json',['open.json','mech_grades.json','speed_grades.json'])
if __name__=='__main__':
 if sys.argv[1]=='timed':timed(int(sys.argv[2]),sys.argv[3])
 elif sys.argv[1]=='calibrate':calibrate()
 elif sys.argv[1]=='blind':blind()

