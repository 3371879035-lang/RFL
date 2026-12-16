"""Branch refuge: public local walk distances, deliberate wall-crossing jumps and patrol."""
import numpy as np
from navigator471 import geometry,distance,PX,PY,V
def refuge(o,xy,trail,center,variant,head,reach):
 raw=o.local_roads.tobytes();h=distance(raw,220);mob=o.monster_positions[o.monster_visible]-xy;near=np.abs(mob).max(1).min() if len(mob) else 99
 threat=np.minimum.reduce([distance(raw,int(220+y*21+x)) for x,y in mob]) if len(mob) else np.full(441,24)
 step,land=geometry(raw);lx=220+land*(V[:,0]+21*V[:,1]);length=h[lx];walls=land>step+1
 # Prefer crossing a walk barrier over running along a corridor; reserve a charged jump if behind a wall already.
 if o.legal[8] and len(mob) and threat[220]<=(12,18,25)[variant%3]:
  gains=np.minimum(32,threat[lx])-min(32,threat[220]);sc=gains+.25*np.minimum(24,length)+.55*walls
  sc[land<=2]=-100;sc[threat[lx]<=3]=-100
  if np.max(sc)>=(5,8,11)[variant%3]:return int(sc.argmax())+8
 # Choose a trajectory to a distant public frontier; never use instantaneous Euclidean repulsion through walls.
 act=np.flatnonzero(reach>0);nodes=220+V[act,0]+21*V[act,1];ds=np.stack([distance(raw,int(i)) for i in nodes])
 target=np.asarray(center)-xy;rad=np.maximum(abs(PX-target[0]),abs(PY-target[1]))
 forward=(PX*V[head,0]+PY*V[head,1]);front=np.maximum(abs(PX),abs(PY))==10
 recent=np.zeros((21,21));prev=np.asarray(trail[-50:])-xy;ok=np.abs(prev).max(1)<=10;np.add.at(recent,(prev[ok,1]+10,prev[ok,0]+10),1)
 # Distance beyond the frontier matters. When no pursuer visible, keep travelling rather than bouncing at the viewing boundary.
 way=.50*np.minimum(30,threat)+1.0*h+2.8*front+.12*np.clip(rad,0,30)+.24*forward-.9*recent.ravel()
 if variant>=15:way+=(PX*(-target[1])+PY*target[0])/(1+max(abs(target)))*.45
 way[(h<5)|(h>17)]=-1000
 score=(way-1.5*ds).max(1)+.6*np.minimum(20,threat[nodes])-2.5*recent.ravel()[nodes]-.1*(act!=head)
 score-=80*(threat[nodes]<=2)
 return int(act[np.argmax(score)])

