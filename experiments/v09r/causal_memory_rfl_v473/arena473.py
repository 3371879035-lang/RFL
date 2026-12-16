"""Sampler sees kernel state; public program below receives observation and its own history only."""
import sys,hashlib,time,struct
from pathlib import Path
D=Path(__file__).resolve().parent;sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent/'chained_spatial_rfl_v471'))
import world471 as L
from navigator471 import distance,geometry,V
import numpy as np
N=L.N;W=N.W
def seed(*x):return N.ar.w.seed('473',*x)
def init(r,t,layout=None):
 ep=4*(seed(r,'map')%(4 if r%2==0 else 8))+int(r%2==0);u=W.World(N.bank(),seed(r,'spawn'),'eval',ep)
 if layout is not None:u.treasures[:]=layout[:10];u.buffs[:]=layout[10:]
 u.uniform=W.rng_for(seed(r,t),'innovations').random(u.uniform.shape);return u
def layoutset(r,foot):
 w=init(r,0);org=np.vstack([w.treasures,w.buffs]);allp=[org]
 for s,ix in [('boost',[10,11]),('treasure',list(range(10)))]:
  new=org.copy();chg=[i for i in ix if not foot[org[i,1],org[i,0]]]
  allow=~foot.copy()
  for i,(x,y) in enumerate(org):
   if i not in chg:allow[y,x]=False
  pos=w.coords[allow[w.coords[:,1],w.coords[:,0]]]
  if chg:new[chg]=pos[np.random.default_rng(seed(r,s,'conditional-draw')).choice(len(pos),len(chg),replace=False)]
  allp.append(new)
 return allp
def obsbytes(o):
 return b''.join(np.ascontiguousarray(a).tobytes() for a in (o.image,o.scalar,o.legal,np.asarray(o.hero,dtype='i2'),o.monster_positions,o.monster_visible,o.local_roads))
def publicstep(o,head,trail,q,state,t):
 xy=o.hero;stuck=len(trail)>1 and trail[-1]==trail[-2];base,tags,par=N.grid_state(o,head,xy,stuck,t);reach,scr,dist,jump,_=par
 base=N.grid_edit(3,par,base) if tags[0] else base
 if q==0:return base
 # Public refuge: save sprint for a useful wall-crossing / substantial lead, rather than spend it to collect.
 raw=o.local_roads.tobytes();m=o.monster_positions[o.monster_visible]-xy
 if jump and len(m) and dist<=8:
  walk,land=geometry(raw);th=np.minimum.reduce([distance(raw,220+int(y)*21+int(x)) for x,y in m]);dest=220+land*(V[:,0]+21*V[:,1]);gain=np.minimum(28,th[dest])-min(28,th[220])+1.5*(land>walk+1)
  gain[land<3]=-99
  if gain.max()>=7:return int(gain.argmax())+8
 a=base%8;act=np.flatnonzero(reach>0)
 if not len(act):return base
 if len(m):
  clr=np.max(abs(V[act,None,:]-m[None,:,:]),axis=2).min(1);safe=act[clr>=min(4,max(2,dist-1))]
 else:safe=act
 if not len(safe):safe=act
 # Two shared branch orientations, latched at the first junction and once again after a native pickup.
 sign=1 if q%2 else -1;seek=q>=3
 if state['pick']:
  state['turned']=False;state['pick']=False
 boost=np.argwhere(o.image[2]!=0) if seek else []
 if len(boost):
  ds=np.minimum.reduce([distance(raw,int(y)*21+int(x)) for y,x in boost]);node=220+V[safe,0]+21*V[safe,1];good=(ds[node]<ds[220]) & (ds[220]+2<dist)
  if good.any():
   vv=np.where(good,ds[node]-.015*reach[safe],1e5);return int(safe[vv.argmin()])
 if state['latch'] and state['direction'] in safe:
  state['latch']-=1;return state['direction']
 if tags[2] and not state['turned']:
  elig=safe[reach[safe]>=3]
  if len(elig):
   turn=((sign*(elig-head))%8);v=reach[elig]*.18+np.isin(turn,[1,2,3])*2.5-(turn==4)*2
   a=int(elig[v.argmax()]);state.update(turned=True,latch=3,direction=a);return a
 # Avoid immediate backward step under threat, without seeking invisible items.
 if dist<=8 and (xy[0]+int(V[a,0]),xy[1]+int(V[a,1])) in trail[-5:]:
  rank=[reach[i]*.3+scr[i]*.3+3*((xy[0]+int(V[i,0]),xy[1]+int(V[i,1])) not in trail[-5:]) for i in safe];a=int(safe[np.argmax(rank)])
 return a
def run(r,t,q,layout=None,cap=256,record=False,prefix=False):
 u=init(r,t,layout);o=u.observe();trail=[o.hero];head=0;state=dict(latch=0,turned=False,pick=False,direction=0)
 trace=[];H=hashlib.sha256();steps=pickups=seen=0
 if prefix:H.update(obsbytes(o))
 for i in range(cap):
  xy=o.hero;a=publicstep(o,head,trail,q,state,i);pre=o; o,f=u.step(a);steps+=1;pickups+=f.buff_pickup
  trail.append(o.hero);head=(a+2)%8 if xy==o.hero else a%8;state['pick']=bool(f.buff_pickup)
  if prefix:H.update(bytes((a,int(f.captured),int(f.completed),f.pickup,f.buff_pickup)));H.update(obsbytes(o))
  if record:
   b=np.argwhere(pre.image[2]!=0);seen+=bool(len(b));trace.append([*xy,a,*o.hero,[[xy[0]+int(x)-10,xy[1]+int(y)-10] for y,x in b],int(f.buff_pickup),int(round(o.scalar[4]*50)),int(round(o.scalar[3]*32)),[list(map(int,p)) if vis else None for p,vis in zip(pre.monster_positions,pre.monster_visible)]])
  if u.done:break
 # exact reuse certificate: no different object within the public FOV anywhere on the entire reference path.
 foot=np.zeros((64,64),bool)
 for x,y in set(trail):foot[max(0,y-10):y+11,max(0,x-10):x+11]=True
 return [int(f.completed),steps,pickups],foot,trace,H.hexdigest()

