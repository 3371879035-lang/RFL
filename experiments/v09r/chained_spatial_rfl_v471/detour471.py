"""Short local detour, relinquish control to the first repair, rather than replacing the policy."""
import numpy as np
from navigator471 import V,geometry,distance
def steer(o,pos,trail,ctr,variant,head,reach,state):
 rr=(11,20,32)[variant%3];dx=np.array(pos)-ctr;d=max(abs(dx)); raw=o.local_roads.tobytes()
 if state is None:
  if d>rr or sum(reach[::2]>0)<2:return None,None
  state=(pos,len(trail))
 if len(trail)-state[1]>(3,9,18)[variant//3%3] or d>rr+4:return None,state
 walk,land=geometry(raw);dest=220+land*(21*V[:,1]+V[:,0]);dist=distance(raw,220);mob=o.monster_positions[o.monster_visible]-pos
 g=np.minimum.reduce([distance(raw,int(220+x+y*21)) for x,y in mob]) if len(mob) else None
 if o.legal[8]:
  physical=V*land[:,None];delta=np.abs(physical+dx).max(1)-d
  # A legal public dash across a side wall can change branch without walking back into the capture zone.
  value=.8*np.minimum(25,dist[dest])+.5*delta+2*(land>walk+1)+((variant%2)*2-1)*.22*(physical@np.array([-dx[1],dx[0]]))/(d+1)
  if g is not None:value+=np.minimum(22,g[dest])*.9-70*(g[dest]<=3)
  value[land<=2]=-1e4
  if value.max()>6:return int(value.argmax())+8,state
 from refuge471 import refuge
 return refuge(o,pos,trail,ctr,variant,head,reach),state

