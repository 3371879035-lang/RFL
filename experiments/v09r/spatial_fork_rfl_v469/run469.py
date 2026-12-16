from dev469 import *
from scipy.optimize import minimize
import sys
CORE=['world469.py','brain469.py','fit469.py','loop469.py','dev469.py','run469.py','PROTOCOL.md','METHOD.md']
def lock(f,files,**kw):put(f,dict(ns=time.time_ns(),files={str(n):sha(n) for n in files},**kw))
def verify(f):
 for n,h in read(f)['files'].items():assert sha(n)==h,n
def timed(i,tag):
 s=stats(read(f'dev{i}.json'));assert s==read(f'gate{i}.json') and s['passed'];w=read(f'wire{i}.json' if i else 'wire.json');assert len(w)==4 and all(x['base_equiv'] and x['sealed_null'] for x in w)
 deps=set()
 for mod in tuple(sys.modules.values()):
  f=getattr(mod,'__file__',None)
  if f:
   path=Path(f).resolve()
   if D.parents[2] in path.parents and D not in path.parents and path.suffix=='.py' and path.is_file():deps.add(os.path.relpath(path,D))
 extra=[p.name for p in D.iterdir() if p.name.startswith(('warm','short','dev0.','gate','attempt','revision','wire')) or p.name.startswith('dev') and p.suffix=='.json']
 maps=[os.path.relpath(f,D) for f in (N.D/'maps').iterdir()]
 lock('pretrain.json',CORE+extra+list(deps)+maps,splits={s:[roots(s).start,roots(s).stop-1] for s in splits},panel=i,model=tag)
 train('final',list(roots('fit')),900,tag)
def work(arg):
 global nets,data
 op,r=arg
 if op in ('cal','mech','speed') and 'nets' not in globals():nets=[load('final_'+k+'.pt') for k in ('rfl','ordinary')]
 if op=='cal':
  c=context(r);st=begin(c,nets[0],'rfl',mem0());return dict(root=r,pre=st['pre'],ys=[z['y'] for z in evals(c,st['pre']['p'],5000)])
 if op in ('mech','speed'):
  cal=read('cal.json')['coef'];return mech(r,nets[0],cal) if op=='mech' else speed(r,nets,cal)
 x=data[r];return mech_grade(x) if op=='mg' else speed_grade(x)
def init(f):
 global data
 if f:data={x['root']:x for x in read(f)}
def gather(op,rset,f=None):
 with ProcessPoolExecutor(max_workers=6,initializer=init,initargs=(f,)) as ex:return list(ex.map(work,[(op,r) for r in roots(rset)],chunksize=2))
def calibrate():
 verify('pretrain.json');tr=read('final_fit.json');assert tr['seconds']>=900 and tr['mid']>=450
 raw=gather('cal','cal');put('cal_raw.json',raw);x=np.array([z['pre']['logit'] for z in raw]);y=np.array([z['ys'] for z in raw]).mean(1);co=[]
 for l,t in zip(x.T,y.T):
  def obj(w):
   u=w[0]+l*w[1];return (np.logaddexp(0,u)-t*u).mean()+.0005*(w[0]**2+(w[1]-1)**2)
  co.append(minimize(obj,[0.,1.],bounds=[(-15,15),(0,5)]).x.tolist())
 put('cal.json',dict(coef=co,freq=((1+4*y.sum(0))/(2+len(y)*4)).tolist()))
 lock('lock.json',['pretrain.json','final_fit.json','cal_raw.json','cal.json','audit469.py']+[f'{p}_{a}.pt' for p in ('mid','final') for a in ('rfl','ordinary')])
def blind():
 verify('pretrain.json');verify('lock.json')
 for k in ('mech','speed'):put(k+'_commit.json',gather(k,k))
 lock('seal.json',['lock.json','mech_commit.json','speed_commit.json']);verify('seal.json');lock('open.json',['seal.json'])
 for k,op in [('mech','mg'),('speed','sg')]:put(k+'_grades.json',gather(op,k,k+'_commit.json'))
 lock('finish.json',['open.json','mech_grades.json','speed_grades.json'])
if __name__=='__main__':
 if sys.argv[1]=='timed':timed(int(sys.argv[2]),sys.argv[3])
 elif sys.argv[1]=='calibrate':calibrate()
 elif sys.argv[1]=='blind':blind()

