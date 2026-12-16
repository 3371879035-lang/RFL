"""Public taboo-region controller. Does not receive a world, a seed, or future labels."""
import numpy as np
from functools import lru_cache
V=np.asarray([(1,0),(1,-1),(0,-1),(-1,-1),(-1,0),(-1,1),(0,1),(1,1)])
K=np.arange(8)
@lru_cache(maxsize=32768)
def geometry(raw):
 im=np.frombuffer(raw,np.uint8).reshape(21,21)
 jump=np.zeros(8,int);run=np.zeros(8,int)
 for i,(x,y) in enumerate(V):
  for n in range(1,9 if x*y else 11):
   if im[10+y*n,10+x*n]:jump[i]=n
   else:break
  for n in range(1,9 if x*y else 11):
   if im[10+y*n,10+x*n]:run[i]=n
 return jump,run
def route(o,head,xy,trail,orig,target,variant,reach,base,tags,dist):
 # Enter a detour only at a publicly observable branch BEFORE reaching the capture area.
 # Once a branch was chosen, maintain local route while near the taboo zone. No effect elsewhere.
 pos=np.asarray(xy);center=np.asarray(target);rr=(12,23,34)[variant%3];d=max(abs(pos-center))
 if orig is None:
  if (not tags[2] and (variant<12 or sum(reach[::2]>0)<2)) or d>rr:return None,None
  orig=xy
 if d>rr+5 and variant<6:return None,orig
 if variant>=12:
  from refuge471 import refuge
  return refuge(o,xy,trail,target,variant,head,reach),orig
 if variant>=6:
  from navigator471 import navigate
  return navigate(o,xy,trail,target,variant,head,reach),orig
 step,land=geometry(o.local_roads.tobytes());far=bool(variant//3);can=o.legal[8]
 length=np.r_[np.ones(8,int),land];points=pos+np.vstack([V,V])*length[:,None];leg=np.r_[reach>0, (land>=3)&can]
 heading=V[head];road=np.r_[np.minimum(step,7),np.minimum(land,9)]
 # Compare short-horizon branches/jump landings for distance from local hazard and recent trail.
 proj=points+np.vstack([V,V])*np.r_[np.minimum(4,step),np.zeros(8,int)][:,None]
 s=np.maximum(abs(proj-center)[:,0],abs(proj-center)[:,1])*.45+road*.38+np.tile(V@heading,2)*.32
 hunters=o.monster_positions[o.monster_visible]
 if len(hunters):
  close=np.abs(points[:,None]-hunters).max(2).min(1);fclose=np.abs(proj[:,None]-hunters).max(2).min(1)
  s+=1.4*np.minimum(close,11)+.55*np.minimum(fclose,13)-20*(close<=2)
 if trail:
  past=np.asarray(trail[-24:]);s-=1.8*(abs(points[:,None]-past).max(2)<=1).sum(1)
 # Option to follow the boundary rather than march radially out into a cul-de-sac.
 if far:
  axis=pos-center;s+=np.tile(V@np.array([-axis[1],axis[0]])/(1+d),2)*2.0
 s[8:]-=4.5 if dist>6 else 0.5
 s[~leg]=-1e7
 return int(s.argmax()),orig

