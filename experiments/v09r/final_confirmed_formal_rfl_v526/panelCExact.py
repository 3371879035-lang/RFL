import ensembleExact
from score24 import grade as score24
from core526 import *
import panelA as A,panelB as B,panelT,end526
def front(s):
 Q=s.menu()
 if len(Q)<2:return None
 v=s.estimate(Q,s.left)[:,2]
 i,j=np.argsort(-v,kind='stable')[:2]
 return [Q[i],Q[j]],np.asarray([1.,v[i]-v[j],v[i],s.last['bit']==3,len(Q)/16])
def trial(s,c,W):
 sp=task(*c[:2],2,c[2]);s.right=False
 for q in W:s.observe(q,play(sp,q,s.left),True)
 return int(np.diff(s.estimate(W,s.left)[:,2])[0]>0)
def trainprobe(r):
 c=r,0,native.schedule(r,'flow',1)[0]
 s=State(0,[],'r');act(c,s,(),False,1);a=front(s)
 if not a:return r,None
 w,x=a
 return r,(x,trial(s,c,w))
def coef(rows):
 X,y=map(np.asarray,zip(*(z for r,z in rows if z is not None)))
 return np.linalg.solve(X.T@X+np.diag([0.,1.,1.,1.,1.]),X.T@y),y.mean()
def paid(r):
 M=[];bs=[];beta,threshold=raw('probe.coef')
 for j,z in enumerate(native.schedule(r,'flow',8,.225 if r%2==0 else .4)):
  c=r,j,z;s=State(j,M,'r');act(c,s,(),False,1)
  a=front(s);rec=None;t=1
  if a:
   w,x=a;pred=float(x@beta)
   flip=trial(s,c,w) if pred>threshold else None
   if flip is not None:t=2
   rec=(w,x,pred,flip)
  while s.left:
   t+=1;act(c,s,*s.choose(),t)
  M=s.M
  bs.append(dict(plan=s.plan,log=s.log,loss=s.loss,nmem=len(M),probe=rec))
 return dict(r=r,name='r',ab='paid',blocks=bs)
def sequence(r,reset=False,single=False):
 out=[];M=[]
 for j,z in enumerate(native.schedule(r,'flow',8,.225 if r%2==0 else .4)):
  s=State(j,[] if reset else M,'r','single' if single else 'full')
  while s.left:act((r,j,z),s,*s.choose(),len(s.log)+1)
  M=s.M
  out.append(dict(plan=s.plan,log=s.log,loss=s.loss,nmem=len(M)))
 return dict(r=r,name='r',ab='reset' if reset else 'single',blocks=out)
def series(r):return B.batch(r)+[sequence(r,True),sequence(r,False,True),paid(r)]
def seriesgrade(group):
 r=group[0]['r'];y=np.zeros((6,8,16),np.int8);steps=0
 for j,z in enumerate(native.schedule(r,'flow',8,.225 if r%2==0 else .4)):
  for t in range(16):
   sp=task(r,j,901+t,z)
   for k,b in enumerate(group):
    v=play(sp,b['blocks'][j]['plan']);y[k,j,t]=v['bit'];steps+=len(v['state'])
 return y,steps,native.schedule(r,'flow',8,.225 if r%2==0 else .4)
def encounter(r,j,z,M,q):
 s=State(j,M,'r');s.plan=q
 act((r,j,z),s,q,False,1)
 # Starting with a compound cannot block access to fresh single interventions.
 while s.left:act((r,j,z),s,*s.choose(),len(s.log)+1)
 return dict(plan=s.plan,log=s.log,loss=s.loss,nmem=len(s.M)),s.M
def memory(r):
 z,_,alt=native.schedule(r,'pair')
 src,exp=encounter(r,0,z,[],())
 old=src['plan']
 paths=[]
 # Same carried program (including default), reset evidence or retain it.
 for keep in (1,0):
  path=[];M=exp
  for j in range(1,6):
   b,M=encounter(r,j,z,M if keep else [],old)
   path.append(b)
  paths.append(path)
 fork,_=encounter(r,1,alt,exp,old)
 return dict(r=r,z=z,alt=alt,src=src,paths=paths,fork=fork,old=old)
def memgrade(row):
 r,z,alt,old=[row[k] for k in ('r','z','alt','old')]
 def bits(j,w,q,start,n):
  return [play(task(r,j,t,w),q)['bit'] for t in range(start,start+n)]
 assess=[np.array([bits(1,w,old,t,n) for w in (z,alt)]) for t,n in [(401,8),(501,12)]]
 stable=np.array([[bits(j+1,z,b['plan'],601,16) for j,b in enumerate(p)] for p in row['paths']])
 third=np.array([[bits(1,w,q,601,16) for q in (old,b['plan'])] for w,b in ((z,row['paths'][0][0]),(alt,row['fork']))])
 return assess,stable,third
def spatial(r):
 import space526 as P
 return P.plan(r)
def spacegrade(pair):
 import space526 as P
 return P.grade(pair)

if __name__=='__main__':
 assert read('gateB.json')['passed']
 roots=read('roots.json')
 check('probe.lock')
 if sys.argv[1]=='fit':
  rows=jobs(trainprobe,roots['fit'][:512])
  dump('probe.train',rows);dump('probe.coef',coef(rows));sys.exit()
 check('lockC.json');check('space.lock')
 tasks=[('mechanism',A.plan,score24),('memory',memory,memgrade),('stream',series,seriesgrade),('spatial',spatial,spacegrade)]
 for k,f,_ in tasks:
  print('commit',k,time.ctime(),flush=True)
  dump(k+'.plan',jobs(f,roots[k]))
 print('commit chain',time.ctime(),flush=True)
 dump('C.cover',jobs(panelT.cover,roots['chain']))
 seal('C.seal',['lockC.json','C.cover']+[k+'.plan' for k,_,_ in tasks])
 put('C.open',dict(time=time.time(),seal=sha('C.seal')))
 for k,_,f in tasks:
  print('score',k,time.ctime(),flush=True)
  dump(k+'.grade',jobs(f,raw(k+'.plan')))
 x=raw('C.cover')
 dump('C.endgrade',jobs(end526.score,x))
 dump('C.cgrade',jobs(panelT.scorecover,x))
 seal('C.finish',['C.open','C.endgrade','C.cgrade']+[k+'.grade' for k,_,_ in tasks])
