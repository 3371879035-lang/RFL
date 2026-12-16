from core497 import *
def batch(r):
 return [simulate((r,w,False,a)) for w,a in (('r','full'),('s','full'),('r','masked'),('r','direct'))]
def score(g):
 r=g[0]['r'];sched=native.schedule(r,'flow',8,.225 if r%2==0 else .4)
 Y=np.empty((4,8,16),np.int8);N=0
 for j,z in enumerate(sched):
  for t in range(16):
   s=task(r,j,901+t,z)
   for k,row in enumerate(g):
    y=play(s,row['blocks'][j]['plan'])
    Y[k,j,t]=y['bit'];N+=len(y['state'])
 return Y,N
if __name__=='__main__':
 check('lockB.json');assert read('gateA.json')['passed']
 data=jobs(batch,read('roots.json')['B'])
 dump('B.plan',data);seal('B.seal',['lockB.json','B.plan'])
 put('B.open',dict(time=time.time(),seal=sha('B.seal')))
 dump('B.grade',jobs(score,data));seal('B.finish',['B.open','B.grade'])
