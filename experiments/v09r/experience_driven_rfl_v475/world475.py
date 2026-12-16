import sys,os,time,hashlib,json,random,functools
from pathlib import Path
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent/'unified_event_rfl_v468'))
import native468 as N
sys.path.insert(0,str(D.parent/'chained_spatial_rfl_v471'))
from region471 import route
import numpy as np
W=N.W;dirs=W.DIR.astype(int);EMPTY=(-1,-1,-1)
splits={'wire':(2810,4),'fit':(2820,512),'cal':(2830,288),'mechanism':(2840,384),'memory':(2850,256),'streams':(2860,160)}
def roots(s):b,n=splits[s];return range(b*10**12,b*10**12+n)
def put(f,x):
 with (D/f).open('x',encoding='utf8') as out:out.write(N.ar.js(x))
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def seed(*v):return N.ar.w.seed('475',*v)
def context(r,e=0,shift=0):return (int(r),e,shift)
def make(c,t):
 r,e,sh=c;ood=int(r//10**12 not in (2820,2900) and r%2==0)
 ep=4*((seed(r,'map')+sh)%(4 if ood else 8))+2*((seed(r,'mode')+sh)%2)+ood
 w=W.World(N.bank(),seed(r,e,'spawn'),'eval',ep);w.uniform=W.rng_for(seed(r,e,t),'innovations').random(w.uniform.shape);return w
def base(c):return (3 if seed(c[0],'incumbent')%2 else 0,*EMPTY)
def site_dist(a,b):return max(abs(a[0]-b[0]),abs(a[1]-b[1]))
def features(o,reach,h,d):
 ds=[(o.monster_positions[j]-o.hero)/10 if o.monster_visible[j] else np.zeros(2) for j in (0,1)]
 return [*(reach/7),*np.eye(8)[h],*ds[0],*ds[1],*o.monster_visible.astype(float),float(o.legal[8]),min(d,11)/11]
def reference(c,tape,p,cap=256,detail=False,receipt=False):
 spatial=[]
 z=make(c,tape);o=z.observe();head=0;path=[o.hero];keysites=[];ev=[None,None];when=[-1,-1];routehit=-1;localhit=-1;heading=None;origin=None;fired=False;heldsteps=0;actions=[];stuck=False
 policy,X,Y,exitdir=p;inc=base(c)[0]
 for t in range(min(256,cap)):
  xy=o.hero;b,tags,(reach,scr,dist,jump,hh)=N.grid_state(o,head,xy,stuck,t)
  # Observe candidate locations before action. Merge nearby cells of the same open junction.
  if tags[2] and (not keysites or all(site_dist(xy,k['xy'])>2 for k in keysites)):
   keysites.append(dict(xy=xy,t=t,feat=features(o,reach,head,dist),ex=[i for i in (0,2,4,6) if reach[i]>=4]))
  a=b
  if tags[0]:a=N.grid_edit(inc if policy in (1,2) else policy,(reach,scr,dist,jump,hh),b)
  nxt=tuple(np.array(xy)+dirs[a%8])
  if policy in (1,2) and dist<=8 and nxt in path[-5:]:
   rank=scr*.3+reach*.3+np.array([0 if tuple(np.array(xy)+d) in path[-5:] else 3 for d in dirs]);rank[reach==0]=-100
   if policy==2:rank+=np.array([.7 if (i-head)%8 in (1,2,3) else 0 for i in range(8)])
   a=int(rank.argmax());a+=8*int(policy==2 and jump and dist<=6)
  ref=N.grid_edit(inc,(reach,scr,dist,jump,hh),b) if tags[0] and policy!=inc else (a if policy==inc else b)
  if heading is not None and ((tags[2] and site_dist(xy,origin)>=4) or reach[heading]==0):heading=None
  if 0<=exitdir<16 and not fired and tags[2] and site_dist(xy,(X,Y))<=2 and reach[exitdir%8]>=3:
   origin=xy;heading=exitdir%8;fired=True
  localchanged=(a!=ref)
  if X==-2 and tags[2] and a==b:
   legacy=N.grid_edit(exitdir,(reach,scr,dist,jump,hh),b)
   if legacy!=a:
    if routehit<0:routehit=t
    a=legacy
  if heading is not None:
   action=heading+8*int(exitdir>=8 and jump and dist<=10 and reach[heading]>=4)
   if a!=action and routehit<0:routehit=t
   a=action;heldsteps+=1
  else:
   other=None
   if exitdir>=16:other,origin=route(o,head,xy,path,origin,(X,Y),exitdir-16,reach,a,tags,dist)
   if other is not None and other!=a:
    if routehit<0:routehit=t
    a=other;heldsteps+=1
   elif localchanged and localhit<0:localhit=t
  pre=o;o,f=z.step(a);stuck=o.hero==xy;head=(a+2)%8 if stuck else a%8
  if receipt:
   rel=[(int(o.monster_positions[j][0])-o.hero[0],int(o.monster_positions[j][1])-o.hero[1],1) if o.monster_visible[j] else (0,0,0) for j in (0,1)]
   spatial.append([*xy,*o.hero,a,int(tags[2]),int(tags[2] and dist>8),*rel[0],*rel[1],*reach,int(jump),int(dist),int(f.buff_pickup),round(50*float(o.scalar[4])),round(32*float(o.scalar[3])),[(int(x)-10,int(y)-10) for y,x in np.argwhere(pre.image[2])]])
  es=[bool(dist<=8 and o.hero in path[-5:]),bool(any(o.monster_visible[j] and site_dist(o.hero,o.monster_positions[j])<=3 for j in (0,1)))]
  for i,x in enumerate(es):
   if x and ev[i] is None:ev[i]=xy;when[i]=t
  path.append(o.hero)
  if detail:actions.append(a)
  if z.done:break
 return dict(y=[int(ev[0] is None),int(ev[1] is None),int(f.completed)] if z.done else None,n=t+1,sites=keysites,ev=ev,when=when,path=path,actions=actions,routehit=routehit,localhit=localhit,heldsteps=heldsteps,spatial=spatial)
def trim(v):return {k:v[k] for k in ('y','n','ev','when','routehit','localhit','heldsteps')}
def repair(a,b):return a['y'][2]==b['y'][2]==0 and a['when'][0]>=0 and b['y'][0]==1 and b['n']>a['when'][0]


import ctypes as ct
kernel=ct.CDLL(str(D/'kernel.dll')).run
kernel.argtypes=[ct.c_void_p]*5+[ct.c_int]*2+[ct.c_void_p]*2+[ct.c_int]*6+[ct.c_void_p]
@functools.lru_cache(16)
def initial(c):
 w=make(c,0);return w,np.ascontiguousarray(np.vstack([w.hero,w.treasures,w.buffs,w.monsters[0]]),dtype='i2')
def roll(c,tape,p,cap=256,detail=False,receipt=False):
 w,start=initial(c);a=np.zeros((256,40),'i');u=W.rng_for(seed(c[0],c[1],tape),'innovations').random(w.uniform.shape)
 n=kernel(*(v.ctypes.data for v in [w.roads,w.index,w.coords,w.neighbor,w.distances]),len(w.coords),int(w.mode),start.ctypes.data,u.ctypes.data,base(c)[0],*p,min(cap,256),a.ctypes.data)
 a=a[:n];path=[tuple(map(int,w.hero)),*map(tuple,a[:,2:4].tolist())]
 wh=[-1,-1];ev=[None,None];sites=[]
 for t in np.where(a[:,22]<=8)[0].tolist():
  if path[t+1] in path[max(0,t-4):t+1]:wh[0]=t;ev[0]=path[t];break
 def first(test):
  k=np.flatnonzero(test);return int(k[0]) if len(k) else -1
 wh[1]=first(((a[:,9]>0)&(abs(a[:,7:9]).max(1)<=3))|((a[:,12]>0)&(abs(a[:,10:12]).max(1)<=3)))
 if wh[1]>=0:ev[1]=path[wh[1]]
 if receipt:
  for t in np.flatnonzero(a[:,5]).tolist():
   xy=path[t]
   if all(site_dist(xy,k['xy'])>2 for k in sites):sites.append(dict(xy=xy,t=t,ex=[i for i in (0,2,4,6) if a[t,13+i]>=4]))
 lost=bool(a[-1,34]);y=[int(i<0) for i in wh]+[int(not lost)] if lost or n==256 else None
 return dict(y=y,n=n,sites=sites,ev=ev,when=wh,path=path,routehit=first(a[:,31]),localhit=first(a[:,33]),heldsteps=int(a[:,32].sum()),actions=a[:,4].tolist(),spatial=a if receipt else None)
def parity(r):
 c=context(r);v=roll(c,0,base(c),receipt=True);xy=v['path'][0];qs=[base(c),(2,*EMPTY),*[(2,*xy,k) for k in (28,29,30,31,33)]]
 if v['sites']:qs.append((2,*v['sites'][0]['xy'],8))
 frames=0
 for j,q in enumerate(qs):
  a=roll(c,j,q,receipt=True);b=reference(c,j,q,receipt=True,detail=True)
  assert trim(a)==trim(b),(r,j,trim(a),trim(b))
  for k,row in enumerate(b['spatial']):
   line=a['spatial'][k].tolist();assert line[:26]==row[:26] and [tuple(line[27+2*i:29+2*i]) for i in range(line[26])]==row[26],(r,j,k,line,row)
  frames+=a['n']
 return dict(r=r,frames=frames,cases=len(qs))
if __name__=='__main__':
 for r in roots('wire'):print(parity(r))
