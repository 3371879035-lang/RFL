import sys,os,time,hashlib,json,random,functools
from pathlib import Path
sys.dont_write_bytecode=True
LOCAL=Path(__file__).resolve().parent;D=LOCAL.parent/'centered_transfer_rfl_v493';sys.path.insert(0,str(D.parent/'unified_event_rfl_v468'))
import native468 as N
sys.path.insert(0,str(D.parent/'chained_spatial_rfl_v471'))
from region471 import route
import numpy as np
W=N.W;dirs=W.DIR.astype(int);EMPTY=(-1,-1,-1)
splits=dict(wire=(6510,8),snr=(6511,96),fit=(6520,1024),cal=(6521,128),transfer=(6530,256),ab=(6531,256),mechanism=(6541,768),challenge=(6541,256),memory=(6550,512),streams=(6560,512))
def compile_plan(q):
 if len(q)==10:return tuple(q)
 assert len(q)==13 and 28<=q[6]<40 and q[9]<8 and q[12] in (17,19)
 return (2,*q[4:])
def single_b(o,q):return (*o[:4],*q[7:],*(() if len(q)==13 else EMPTY))
def roots(s):b,n=splits[s];return range(b*10**12,b*10**12+n)
def put(f,x):
 with (D/f).open('x',encoding='utf8') as out:out.write(N.ar.js(x))
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def seed(*v):return N.ar.w.seed('493',*v)
def context(r,e=0,shift=0):return (int(r),e,shift)
def make(c,t):
 r,e,sh=c;ood=int(r//10**12 not in (6511,6520,6521) and r%2==0)
 ep=4*((seed(r,'map')+sh)%(4 if ood else 8))+2*((seed(r,'mode')+sh)%2)+ood
 w=W.World(N.bank(),seed(r,e,'spawn'),'eval',ep);w.uniform=W.rng_for(seed(r,e,t),'innovations').random(w.uniform.shape);return w
def base(c):return (3 if seed(c[0],'incumbent')%2 else 0,*EMPTY)
def site_dist(a,b):return max(abs(a[0]-b[0]),abs(a[1]-b[1]))
def features(o,reach,h,d):
 ds=[(o.monster_positions[j]-o.hero)/10 if o.monster_visible[j] else np.zeros(2) for j in (0,1)]
 return [*(reach/7),*np.eye(8)[h],*ds[0],*ds[1],*o.monster_visible.astype(float),float(o.legal[8]),min(d,11)/11]
def reference(c,tape,p,cap=256,detail=False,receipt=False):
 p=compile_plan(p);spatial=[]
 z=make(c,tape);o=z.observe();head=0;path=[o.hero];keysites=[];ev=[None,None];when=[-1,-1];routehit=-1;localhit=-1;heading=None;origin=None;fired=False;heldsteps=0;actions=[];stuck=False
 policy,X,Y,exitdir=p[:4];inc=base(c)[0]
 locked=[0,0];edits=[p[4:7],p[7:10]];held=[0,0];applied=[False,False];trigger=[-1,-1]
 for (px,py,d) in edits:
  if 28<=d<40:X,Y,exitdir=px,py,d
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
  for j,(px,py,d) in enumerate(edits):
   prior=a;dis=site_dist(xy,(px,py))
   if d>=40:
    if dis<=9 and (dist<=8 or not jump):applied[j]=True
    if applied[j]:
     from refuge471 import refuge
     a=refuge(o,xy,path,(px,py),12 if d==40 else 17,head,reach)
    if a!=prior and trigger[j]<0:trigger[j]=t
    continue
   if d>=28:
    if origin is not None and routehit==t:trigger[j]=t
    continue
   if d<0:continue
   if d<8:
    if not applied[j] and tags[2]:
     want=d;valid=dis<=2
     if px>=256:
      want=(head+d)%8
      mask=sum(int(reach[(head+k)%8]>=3)<<k for k in range(8))
      rels=[o.monster_positions[i]-o.hero for i in range(2) if o.monster_visible[i]]
      dot=int(np.dot(min(rels,key=lambda u:max(abs(u))),dirs[want])) if rels else 0
      danger=2 if dist<=6 else int(dist<=10)
      valid=((px-256)^mask).bit_count()+abs(danger-py//3)+abs(1+(dot>0)-(dot<0)-py%3)<=3
     if valid and reach[want]>=3:held[j]=4;applied[j]=True;locked[j]=want
    if held[j] and reach[locked[j]]:a=locked[j];held[j]-=1
    else:held[j]=0
   elif dis<=10:
    if d==16 and a<8 and jump and dist<=6 and reach[a]>=3:a+=8
    if d==17 and a>=8 and dist>4 and reach[a%8]>0:a-=8
    if d==19 and dist>8 and a<8:
     goal=11
     for yy,xx in np.argwhere(o.image[2]):
      p0=np.array([xx-10,yy-10]);ll=int(max(abs(p0)))
      for kk in range(8):
       if ll<goal and reach[kk]>=ll and np.array_equal(dirs[kk]*ll,p0):a=kk;goal=ll
    if d==18 and dist<=8 and tuple(np.array(xy)+dirs[a%8]) in path[-5:]:
     s=scr*.3+reach*.3+np.array([0 if tuple(np.array(xy)+r) in path[-5:] else 3 for r in dirs]);s[reach==0]=-100;a=int(s.argmax())+8*int(jump and dist<=6)
   if a!=prior and trigger[j]<0:trigger[j]=t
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
 return dict(trigger=trigger,y=[int(ev[0] is None),int(ev[1] is None),int(f.completed)] if z.done else None,n=t+1,sites=keysites,ev=ev,when=when,path=path,actions=actions,routehit=routehit,localhit=localhit,heldsteps=heldsteps,spatial=spatial)
def trim(v):return {k:v[k] for k in ('trigger','y','n','ev','when','routehit','localhit','heldsteps')}
def repair(a,b):return a['y'][2]==b['y'][2]==0 and a['when'][0]>=0 and b['y'][0]==1 and b['n']>a['when'][0]


import ctypes as ct
dll=ct.CDLL(str(D/'kernel.dll'));original_run=dll.run
accelerator=ct.CDLL(str(LOCAL/'policy541.dll'))
kernel=accelerator.run
dll.replay.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
dll.replay.restype=None
kernel.argtypes=[ct.c_void_p]*5+[ct.c_int]*2+[ct.c_void_p]*2+[ct.c_int]*6+[ct.c_void_p]*3
original_run.argtypes=kernel.argtypes
@functools.lru_cache(16)
def initial(c):
 w=make(c,0);return w,np.ascontiguousarray(np.vstack([w.hero,w.treasures,w.buffs,w.monsters[0]]),dtype='i2')
def roll(c,tape,p,cap=256,detail=False,receipt=False):
 p=compile_plan(p);w,start=initial(c);a=np.zeros((256,40),'i');u=W.rng_for(seed(c[0],c[1],tape),'innovations').random(w.uniform.shape)
 ed=np.ascontiguousarray(p[4:],dtype='i');assert len(ed)==6
 frames=np.empty((256,768),'u1') if receipt else None
 n=kernel(*(v.ctypes.data for v in [w.roads,w.index,w.coords,w.neighbor,w.distances]),len(w.coords),int(w.mode),start.ctypes.data,u.ctypes.data,base(c)[0],*p[:4],min(cap,256),a.ctypes.data,ed.ctypes.data,frames.ctypes.data if receipt else None)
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
 return dict(frames=frames,trigger=[first(a[:,35]),first(a[:,36])],y=y,n=n,sites=sites,ev=ev,when=wh,path=path,routehit=first(a[:,31]),localhit=first(a[:,33]),heldsteps=int(a[:,32].sum()),actions=a[:,4].tolist(),spatial=a if (receipt or detail) else None)

def incumbent(c):return (2,*initial(c)[0].observe().hero,30,*EMPTY,*EMPTY)
def setedit(q,one=EMPTY,two=EMPTY):return (*q[:4],*one,*two)
def parity(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True);xy=v['path'][0];p=v['path'][-1];qs=[q]
 u=next((s for s in v['sites'] if s['ex']),None)
 fork=(*u['xy'],u['ex'][0]) if u else (*xy,2)
 qs+=[setedit(q,(*p,k)) for k in (28,29,33,16,17,18)]+[setedit(q,fork),setedit(q,(*p,19),fork),setedit(q,(*p,18),(*xy,33)),setedit(q,(*xy,29),(*p,16))]
 qs+=[setedit(q,(*p,30),fork)+(*xy,j) for j in (17,19)]
 frames=hit=0
 for j,k in enumerate(qs):
  a=roll(c,j,k,receipt=True);b=reference(c,j,k,receipt=True,detail=True)
  assert trim(a)==trim(b),(r,k,trim(a),trim(b))
  for t,row in enumerate(b['spatial']):
   line=a['spatial'][t].tolist();assert line[:26]==row[:26] and [tuple(line[27+2*i:29+2*i]) for i in range(line[26])]==row[26],(r,j,t,line,row)
  frames+=a['n'];hit+=min(a['trigger'])>=0
 return dict(r=r,frames=frames,cases=len(qs),dual=hit)
if False:
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(8) as p:rows=list(p.map(parity,roots('wire')))
 print(rows);put('parity.json',rows)

fast=ct.CDLL(str(LOCAL/'policy541.dll'))
fast.replay.argtypes=dll.replay.argtypes
fast.replay.restype=None
def divergence(z,qs,overlay=False,original=False):
 u=np.ascontiguousarray([compile_plan(q) for q in qs],'i');out=np.full((len(qs),2),-1,'i')
 (dll if original else fast).replay(z['frames'].ctypes.data,z['n'],u.ctypes.data,(-1 if overlay else 1)*len(qs),out.ctypes.data)
 return [tuple(x) for x in out.tolist()]
def pressure(z):
 a=z['spatial'];return np.flatnonzero((a[:,22]<=5)&(a[:,21]==0)&((a[:,13:21:2]>=4).sum(1)<=1))
def hazard(z):
 a=pressure(z)
 return [int(a[0]),*z['path'][a[0]]] if len(a) else None
def localtime(z,event):
 if not event:return -1
 return next((int(i) for i in pressure(z) if site_dist(z['path'][i],event[1:])<=3),-1)
