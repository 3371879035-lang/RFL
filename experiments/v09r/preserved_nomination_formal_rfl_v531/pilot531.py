import ensemble530
from core530 import *
from general531 import General as Resolve
import chain531
def run(r,j,z,M,old,arm,mode):
 s=(Resolve if mode!='base' else State)(j,[] if mode=='clear' else M,arm)
 s.plan=old
 while s.left:
  q,pay=s.choose() if s.log else (old,False)
  assert not pay
  act((r,j,z),s,q,pay,len(s.log)+1)
 return dict(plan=s.plan,log=s.log,loss=s.loss,nmem=len(s.M)),s.M
def memory(r):
 z,_,alt=native.schedule(r,'pair')
 out=[]
 for arm in 'rsd':
  src,M0=run(r,0,z,[],(),arm,'base');old=src['plan']
  for k in ('base','new'):
   paths=[]
   for keep in [True,False]:
    M=M0;bs=[]
    for j in range(1,6):
     b,M=run(r,j,z,M if keep else [],old,arm,k)
     bs.append(b)
    paths.append(bs)
   fork=run(r,1,alt,M0,old,arm,k)[0]
   out.append(dict(r=r,arm=arm,mode=k,src=src,old=old,paths=paths,fork=fork))
 return out
def memgrade(group):
 r=group[0]['r'];z,_,alt=native.schedule(r,'pair')
 cache={}
 def bits(j,w,q,start,n):
  key=j,w,q,start,n
  if key not in cache:cache[key]=[play(task(r,j,t,w),q)['bit'] for t in range(start,start+n)]
  return cache[key]
 def grade(d):
  old=d['old']
  a=[np.array([bits(1,w,old,t,n) for w in (z,alt)]) for t,n in [(401,8),(501,12)]]
  st=np.array([[bits(j+1,z,b['plan'],601,16) for j,b in enumerate(path)] for path in d['paths']])
  t=np.array([[bits(1,w,q,601,16) for q in (old,b['plan'])] for w,b in ((z,d['paths'][0][0]),(alt,d['fork']))])
  return a,st,t
 return [grade(d) for d in group]
def stream(r):
 out=[]
 plan=native.schedule(r,'flow',8,.225 if r%2==0 else .4)
 for arm,mode in [(a,m) for a in 'rsd' for m in ('base','new')]+[('r','clear')]:
  M=[];bs=[]
  for j,z in enumerate(plan):
   b,M=run(r,j,z,M,(),arm,mode);bs.append(b)
  out.append(dict(r=r,name=arm,method=mode,blocks=bs,ab='full'))
 return out
def flowgrade(group):
 r=group[0]['r'];y=np.zeros((len(group),8,16),np.int8)
 laws=native.schedule(r,'flow',8,.225 if r%2==0 else .4)
 for j,z in enumerate(laws):
  for t in range(16):
   sp=task(r,j,901+t,z)
   cache={}
   for i,col in enumerate(group):
    q=col['blocks'][j]['plan']
    if q not in cache:cache[q]=play(sp,q)['bit']
    y[i,j,t]=cache[q]
 return y,laws
if __name__=='__main__':
 for f,h in read('fixture.json').items():assert sha(f)==h
 put('pilot_roots.json',{k:list(range(a,a+(2048 if k=='chain' else 512))) for k,a in [('memory',15700100000000000),('stream',15700200000000000),('chain',15700300000000000)]})
 seal('pilot.lock',sorted(p.name for p in Path().glob('*.py'))+['PILOT.md','pilot_roots.json','before530.json','fixture.json','diag.finish','matched531.npz','fit531.json','DIAG.md','diag.pkl','diag.lock','diag.json']+list(read('fixture.json')))
 roots=read('pilot_roots.json')
 phases=[('chain',chain531.propose,chain531.score),('stream',stream,flowgrade),('memory',memory,memgrade)]
 for k,fn,g in phases:
  print(time.ctime(),k,flush=True)
  dump(k+'.plan',jobs(fn,roots[k]))
 seal('pilot.seal',['pilot.lock']+[k+'.plan' for k,_,_ in phases])
 check('pilot.lock');check('pilot.seal')
 put('pilot.open',dict(time=time.time(),seal=sha('pilot.seal')))
 for k,fn,g in phases:
  print(time.ctime(),k,'grade',flush=True)
  dump(k+'.grade',jobs(g,raw(k+'.plan')))
 seal('pilot.finish',['pilot.open']+[k+'.grade' for k,_,_ in phases])
 print(time.ctime(),'sealed',flush=True)
