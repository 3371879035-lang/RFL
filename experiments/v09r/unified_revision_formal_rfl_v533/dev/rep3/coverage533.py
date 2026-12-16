"""Observed actions only. Estimate conditional co-coverage on paired training tapes."""
from language533 import *
from collections import Counter
def signature(v,b):
 r,j,lo,hi,d=b
 hits=tuple(t for t,(x,a,u) in enumerate(zip(v['state'],v['request'],v['submitted'])) if a==r and lo<=(*x,t)[j]<=hi and d!=u)
 # Public residual bottleneck: queue/slack for late, hot/friction for damage.
 axis=v['bit']
 pressure=[x[5]-x[2] if axis==2 else x[0]+x[4] for x in v['state']]
 pivot=sorted(pressure)[len(pressure)//2]
 footprint=0
 for t in hits:
  level=int(pressure[t]>=pivot)
  directed=int((d>v['submitted'][t])==(axis==2))
  footprint|=1<<(level+2*directed+4*int(t*2>=len(pressure)))
 return (hits[0],d,j,hits,footprint)
def legacy(u,v):
 return (4 if u[3]==v[3] and u[1]==v[1] else 3 if u[:2]==v[:2] else 2 if u[0]==v[0] else 1 if u[1]==v[1] else 0)*2+int(u[2]==v[2])
def relation(u,v):
 # Which of the remaining fault cells have already been targeted?
 return legacy(u,v)*3+(2 if u[4]&v[4]==u[4] else 1 if u[4]&v[4] else 0)
def collect(v,opts,sets,rng):
 # uniform tapes, then a successful B. Estimate redundancy of hypothetical already-chosen B'.
 sig=[signature(v,b) for b in opts]
 out=[]
 for hit in sets:
  if not hit:continue
  live=set(hit)
  for i in rng.sample(hit,min(5,len(hit))):
   for j in range(len(opts)):
    if i!=j:out.append((v['bit'],relation(sig[i],sig[j]),int(j in live)))
 return list(Counter(out).items())
def greedy(scores,v,pool,counts,old=False):
 sig=[signature(v,x[1]) for x in pool]
 if v['bit'] not in (1,2):
  tables=read('coverage.json')['baseline']
  p=(np.array(tables['1'])+tables['2'])/2;old=True
 else:p=counts[str(v['bit'])]
 # expected new tape mass = support * fraction not already captured
 value=np.exp(-np.logaddexp(0.,-scores.astype(float)))
 chosen=[]
 for _ in range(7):
  j=int(value.argmax());chosen.append(j)
  value*=np.array([1-p[(legacy if old else relation)(x,sig[j])] for x in sig])
  value[chosen]=-1
 return chosen
