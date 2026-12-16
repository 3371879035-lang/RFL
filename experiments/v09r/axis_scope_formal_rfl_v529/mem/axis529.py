"""Current public evidence vs prior public blocks. No access to environment, roots, files or scores."""
import numpy as np
from math import lgamma,log,exp
from collections import Counter
from functools import lru_cache
class Evidence(np.ndarray):
 def __array_finalize__(self,src):
  self.logtrust=getattr(src,'logtrust',None)
@lru_cache(maxsize=4096)
def marginal(counts):
 k=len(counts)
 return lgamma(k/2)-lgamma(k/2+sum(counts))+sum(lgamma(.5+i)-lgamma(.5) for i in counts)
def key(row):
 return tuple(row[:38].tolist())
def facts(rows,summary,axis):
 table={}
 def fact(k,b,n=2):
  if k not in table:table[k]=[0]*n
  table[k][int(b)]+=1
 for v in rows:
  fact(('outcome',key(v)),v[38+axis])
  if summary:continue
  x=v[42:210].reshape(14,12)
  a=np.rint(x[:,9]*3).astype(int)
  s=np.rint(x[:,:8]*[10,3,6,8,4,14,15,4]).astype(int)
  for i in range(int(x[:,11].sum())-1):
   u=a[i];b=s[i];c=s[i+1]
   # discharge and delivery under comparable public load
   if axis and b[0]+2*u>3:
    fact(('heat',bool(u and b[4])),c[0]-(b[0]+2*u-3)>0)
   if not axis and u==3 and b[3]>=3 and b[6]>1:
    fact('short',c[5]>b[5]-3)
   if axis and b[7]&2:fact(('damage',int(c[0])),not (c[7]&2))
 return table

def axis_weight(m,summary=False):
 older=np.flatnonzero((m[:,41]>0)&(m[:,-1]>0))
 live=m[(m[:,41]>0)&(m[:,-1]==0)]
 logs=np.zeros(len(m))
 if not len(older) or not len(live):return logs
 bits=live[-1,38:40]
 axes=[int(bits[0])] if bits[0]!=bits[1] else [0,1]
 for age in np.unique(m[older,-1]):
  ix=older[m[older,-1]==age];terms=[]
  for axis in axes:
   seen=facts(live,summary,axis);before=facts(m[ix],summary,axis);bf=0.
   for k in seen:
    if k not in before:continue
    a=tuple(seen[k]);b=tuple(before[k])
    bf+=marginal(tuple(x+y for x,y in zip(a,b)))-marginal(a)-marginal(b)
   terms.append(-np.logaddexp(0,log(8*float(age))-bf))
  logs[ix]=np.logaddexp.reduce(terms)-log(len(terms))
 return logs
