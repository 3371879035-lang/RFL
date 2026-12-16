from core496 import *
import panelA as A,panelB as B
# Unfiltered whole-stream replication plus controller ablations
class Single(State):
 def menu(self):return [q for q in super().menu() if len(q)<2]
def sequence(r,reset=False,single=False):
 out=[];M=[]
 for j,z in enumerate(native.schedule(r,'flow',8,.225 if r%2==0 else .4)):
  s=(Single if single else State)(j,[] if reset else M,'r')
  while s.left:act((r,j,z),s,*s.choose(),len(s.log)+1)
  M=s.M
  out.append(dict(plan=s.plan,log=s.log,loss=s.loss,nmem=len(M)))
 return dict(r=r,name='r',ab='reset' if reset else 'single',blocks=out)
def series(r):return B.batch(r)+[sequence(r,True),sequence(r,False,True)]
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
 assess=np.array([[bits(1,w,old,t,8) for w in (z,alt)] for t in (401,501)])
 stable=np.array([[bits(j+1,z,b['plan'],601,16) for j,b in enumerate(p)] for p in row['paths']])
 third=np.array([[bits(1,w,q,601,16) for q in (old,b['plan'])] for w,b in ((z,row['paths'][0][0]),(alt,row['fork']))])
 return assess,stable,third
def chainplan(r):
 z=native.schedule(r,'flow',1)[0]
 # Same-tape pair in the diagnostic slot. Never condition root eligibility on future scores.
 s=State(0,[],'r');o=play(task(r,0,11,z));s.observe((),o,False)
 q=[(u,) for u in active(o)]
 first=s.estimate(q,s.left)[:,11]
 a=q[int(first.argmax())]
 v=play(task(r,0,11,z),a);s.observe(a,v,False)
 pool=[a+(u,) for u in active(v)]
 second=s.estimate(pool,s.left)[:,11]
 pairs=[pool[i] for i in np.argsort(-second,kind='stable')[:7]];Q=[a,()]
 for u in pairs:Q.extend([u[1:],u])
 Q=list(dict.fromkeys(Q));x=s.query(Q,s.left);m=history(s.M,0);w=load('r')
 def pick(summary):
  out=head(w,m,x,summary);val=out[:,9].copy()
  val[0]=0;val[out[:,2]<out[0,2]]=-np.inf
  return int(val.argmax()),out
 return dict(r=r,z=z,o=o,a=a,receipt=v,Q=Q,first=(q,first),second=(pool,second),full=pick(False),summary=pick(True))
def chaingrade(g):
 rows=[]
 for t in range(701,733):
  sp=task(g['r'],0,t,g['z'])
  rows.append([(v['bit'],bytes(v['executed'])) for v in (play(sp,q) for q in g['Q'])])
 from ceiling496 import assess
 h=dict(r=g['r'],z=g['z'],o=g['o'],repairs=[])
 if g['o']['bit']==0 and g['receipt']['bit'] in (1,2) and any(u!=v for u,v in zip(g['o']['executed'],g['receipt']['executed'])):
  h['repairs']=[(g['a'][0],g['receipt'],[b[1] for b in g['second'][0]])]
 return rows,assess(h) if h['repairs'] else []
def spatial(r):
 import space496 as P
 return P.plan(r)
def spacegrade(pair):
 import space496 as P
 return P.grade(pair)
if __name__=='__main__':
 assert read('gateB.json')['passed']
 check('lockC.json');check('space.lock')
 roots=read('roots.json')
 tasks=[('mechanism',A.plan,A.grade),('chain',chainplan,chaingrade),('memory',memory,memgrade),('stream',series,seriesgrade),('spatial',spatial,spacegrade)]
 for k,f,_ in tasks:
  print('commit',k,flush=True)
  dump(k+'.plan',jobs(f,roots[k]))
 seal('C.seal',['lockC.json']+[k+'.plan' for k,_,_ in tasks])
 put('C.open',dict(time=time.time(),seal=sha('C.seal')))
 for k,_,f in tasks:
  print('score',k,flush=True)
  dump(k+'.grade',jobs(f,raw(k+'.plan')))
 seal('C.finish',['C.open']+[k+'.grade' for k,_,_ in tasks])
