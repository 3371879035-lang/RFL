import ensemble529
from core529 import *
def extra(q,f):
 out=[]
 for t,(x,r,b) in enumerate(zip(f['state'],f['request'],f['submitted'])):
  if b==3:continue
  for j in (2,5,8):
   l=(*x,t)[j];band=(-100,l) if j in (2,8) else (l,100)
   for base in ([q] if len(q)<2 else [q[:1],q[1:]]):
    out.append(base+((r,j,*band,3),))
 return list(dict.fromkeys(out))[:5]
def sample(r):
 M=[];rows=[];seen=False;rng=random.Random(r)
 for j,z in enumerate(native.schedule(r,'flow',8,.225 if r%2==0 else .4)):
  s=State(j,M,'r');opts=[];count=0;chain=0
  while s.left:
   q,pay=s.choose()
   if s.log and s.left>=5 and s.last['bit']==2:
    if s.chain_ready():chain+=1
    else:
     Q=s.menu();opts.append((s.clone(),Q,Q.index(q)))
   act((r,j,z),s,q,pay,len(s.log)+1)
  M=s.M;entry=s.log[0][1]['bit']
  if opts:
   a,Q,i=rng.choice(opts)
   u=a.estimate(Q,a.left)
   add=[v for v in extra(a.plan,a.last) if v not in Q]
   rows.append(dict(r=r,j=j,Q=Q,p=prob(u[:,:3]),v=u[:,9],pick=i,more=add,repeat=seen and entry==2,seen=seen or any(f['bit']==2 for _,f,_ in a.log[:-1]),length=len(a.plan),t=len(a.log),left=a.left,accelerate=[any(n>o for n,o in zip(replay(q,a.last),a.last['submitted'])) for q in Q],n=len(opts),chain=chain))
  seen|=entry==2
 return rows
def grade(row):
 r,j=row['r'],row['j']
 z=native.schedule(r,'flow',8,.225 if r%2==0 else .4)[j]
 return np.array([[play(task(r,j,t,z),q)['bit'] for t in range(1301,1333)] for q in row['Q']+row['more']],np.int8)
if __name__=='__main__':
 for f,h in read('fixture.json').items():assert sha(f)==h
 seal('diag.lock',['diag530.py','DIAG.md','fixture.json','before529.json',*read('fixture.json'),'core529.py','ensemble529.py','language529.py','plant529.py','switch529.py'])
 rows=sum(jobs(sample,range(15300000000000000,15300000000000096)),[])
 dump('diag.plan',rows);seal('diag.seal',['diag.lock','diag.plan'])
 print('sample',len(rows),flush=True)
 put('diag.open',dict(time=time.time(),seal=sha('diag.seal')))
 dump('diag.grade',jobs(grade,rows));seal('diag.finish',['diag.open','diag.grade'])
