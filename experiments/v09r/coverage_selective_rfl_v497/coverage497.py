"""Observed actions only. Estimate conditional co-coverage on paired training tapes."""
from language497 import *
from collections import Counter
def signature(v,b):
 r,j,lo,hi,d=b
 hits=tuple(t for t,(x,a,u) in enumerate(zip(v['state'],v['request'],v['submitted'])) if a==r and lo<=(*x,t)[j]<=hi and d!=u)
 return (hits[0],d,j,hits)
def relation(u,v):
 return (4 if u[3]==v[3] and u[1]==v[1] else 3 if u[:2]==v[:2] else 2 if u[0]==v[0] else 1 if u[1]==v[1] else 0)*2+int(u[2]==v[2])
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
def greedy(scores,v,pool,counts):
 sig=[signature(v,x[1]) for x in pool]
 p=counts[str(v['bit'])]
 # expected new tape mass = support * fraction not already captured
 value=np.exp(-np.logaddexp(0.,-scores.astype(float)))
 chosen=[]
 for _ in range(7):
  j=int(value.argmax());chosen.append(j)
  value*=np.array([1-p[relation(x,sig[j])] for x in sig])
  value[chosen]=-1
 return chosen
