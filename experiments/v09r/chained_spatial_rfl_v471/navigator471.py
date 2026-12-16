"""Reachability on the 21x21 *observed* road patch only; no map census or simulator distance fields."""
from functools import lru_cache
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
import numpy as np
from region471 import V,geometry
Y,X=np.indices((21,21));PX=X.ravel()-10;PY=Y.ravel()-10
@lru_cache(maxsize=9000)
def graph(raw):
 im=np.frombuffer(raw,'u1').reshape(21,21);rr=[];cc=[]
 for dx,dy in V:
  xx=X+dx;yy=Y+dy;ok=(xx>=0)&(xx<=20)&(yy>=0)&(yy<=20);xx=xx.clip(0,20);yy=yy.clip(0,20)
  ok&=(im>0)&(im[yy,xx]>0)
  if dx and dy:ok&=(im[Y,xx]|im[yy,X])!=0
  rr.extend((Y*21+X)[ok]);cc.extend((yy*21+xx)[ok])
 return csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(441,441))
@lru_cache(maxsize=15000)
def distance(raw,node):
 return shortest_path(graph(raw),indices=node,directed=True,unweighted=True).clip(0,80)
def navigate(o,xy,trail,center,variant,head,reach):
 raw=o.local_roads.tobytes();hd=distance(raw,220);delta=np.array(center)-xy;mob=o.monster_positions[o.monster_visible]-xy
 # Non-visible pursuers do not create pseudo-observations. Use spatial occupancy memory for exploration.
 threat=np.minimum.reduce([distance(raw,int(220+y*21+x)) for x,y in mob]) if len(mob) else np.full(441,18.)
 step,land=geometry(raw);dl=np.r_[np.ones(8,int),land];pos=np.vstack([V,V])*dl[:,None];nodes=220+pos[:,0]+21*pos[:,1]
 leg=np.r_[reach>0,(land>=3)&o.legal[8]];act=np.flatnonzero(leg);legnodes=nodes[act];ds=np.stack([distance(raw,int(i)) for i in legnodes])
 rad=np.maximum(abs(PX-delta[0]),abs(PY-delta[1]))
 # Find routes to promising waypoints, not merely the next locally open direction.
 visits=np.zeros((21,21));prev=np.array(trail[-45:])-xy
 ok=np.abs(prev).max(1)<=10;np.add.at(visits,(10+prev[ok,1],10+prev[ok,0]),1)
 end=(np.maximum(abs(PX),abs(PY))>=9)
 safety=np.minimum(24,threat)-.38*ds; progress=np.clip(rad-max(abs(delta)), -7,7)
 values=1.25*safety+.36*progress+.40*end+np.minimum(hd,12)*.35-1.2*visits.ravel()
 rot=(PX*(-delta[1])+PY*delta[0])/(1+max(abs(delta)))
 if variant%2:values+=.55*rot
 else:values-=.55*rot
 values-=.8*ds
 values[(ds>12)|(ds<4)]=-1000
 score=values.max(1)+.90*np.minimum(threat[legnodes],15)-.8*visits.ravel()[legnodes]-.18*(act%8!=head)
 score-=(act>=8)*(3+int(threat[220]>7)*4)
 score-=80*(threat[legnodes]<=2)
 return int(act[score.argmax()])

