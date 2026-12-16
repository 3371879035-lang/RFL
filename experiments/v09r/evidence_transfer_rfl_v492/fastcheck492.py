import world492 as w
from features492 import *
def check(r):
 baseline=w.dll.run
 faster=ct.CDLL(str(D/'fast492.dll')).run;faster.argtypes=baseline.argtypes
 c=context(r);o=incumbent(c);v=roll(c,0,o,receipt=True)
 qs=[o]+select_diverse(candidates(v,o),8,random.Random(r))
 for i,q in enumerate(qs[1:4]):
  z=roll(c,i,q,receipt=True)
  qs.extend(select_diverse(candidates(z,q),10,random.Random(r+i)))
 timings=[0.,0.];n=tot=0
 for j in range(3):
  for q in qs:
   rows=[]
   for a,fn in enumerate([baseline,faster]):
    w.kernel=fn;ts=time.perf_counter();u=roll(c,j,q,receipt=True);timings[a]+=time.perf_counter()-ts;rows.append(u)
   a,b=rows;assert trim(a)==trim(b) and np.array_equal(a['spatial'],b['spatial']) and a['actions']==b['actions']
   tot+=a['n'];n+=1
 return [r,n,tot,timings]
if __name__=='__main__':
 x=pool(check,roots('wire'),4);print(x);put('fastcheck.json',x)