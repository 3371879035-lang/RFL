import os,sys,json,hashlib,time,importlib.util,functools
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'multi_rule_rfl_v463'));import arena463 as ar
sp=importlib.util.spec_from_file_location('spatial468_readonly',D.parent/'spatial_feedback_v179/world.py');W=importlib.util.module_from_spec(sp);sys.modules[sp.name]=W;sp.loader.exec_module(W)
V=ar.w.v
BANK=None
def bank():
 global BANK
 if BANK is None:BANK=W.MapBank(D/'maps')
 return BANK
def write(name,obj):
 with (D/name).open('x',encoding='utf8') as f:f.write(ar.js(obj))
def read(name):return json.loads((D/name).read_bytes())
def sha(name):return hashlib.sha256((D/name).read_bytes()).hexdigest()
def seed(*a):return ar.w.seed('v468',*a)
SPLITS={'wire':(2010,4),'warm':(2020,16000),'dev':(2030,4096),'fit':(2040,200000),'cal':(2050,192),'mechanism':(2060,128),'speed':(2070,64)}
def roots(s,env):a,n=SPLITS[s];return range((a+env)*10**12,(a+env)*10**12+n)
def scen(env,r,e,shift):return (env,int(r),e,int(shift))
def make(c,tape):
 env,r,e,shift=c;k=seed(r,'law')%3
 if env:return V.Session(ar.spec(r,e,tape,(k+shift)%3),V.Identity(),None)
 # New encounter/spawn; fresh *native* monster disturbance tape, conditional on fixed starting scene.
 held=int((r//10**12>=2030 and r//10**12 not in (2040,2041)) and r%2==0)
 mid=(seed(r,'map')+shift)%(4 if held else 8);ep=4*mid+2*((seed(r,'mode')+shift)%2)+held
 z=W.World(bank(),seed(r,e,'spawn'),'eval',ep);z.uniform=W.rng_for(seed(r,e,tape,'motion'),'eval',ep,'environment-innovations').random(z.uniform.shape)
 return z
DX=W.DIR[:,0];DY=W.DIR[:,1]
@functools.lru_cache(maxsize=24000)
def roads(raw):
 img=np.frombuffer(raw,'u1').reshape(21,21);reach=[]
 for dx,dy in W.DIR.tolist():
  n=0
  for k in range(1,8):
   if not img[10+k*dy,10+k*dx]:break
   if dx and dy and not(img[10+(k-1)*dy,10+k*dx] or img[10+k*dy,10+(k-1)*dx]):break
   n=k
  reach.append(n)
 return np.array(reach),sum(x>=4 for x in reach[::2])
def grid_state(o,heading,prev,stuck,t):
 x,y=o.hero;reach,arms=roads(o.local_roads.tobytes());direction=W.DIR[heading].astype(float)
 ds=o.monster_positions[o.monster_visible];danger=99
 if len(ds):
  diff=np.array([x,y])-ds;j=np.abs(diff).max(1).argmin();v=diff[j];danger=int(np.abs(v).max());direction=direction*.85+v/(max(danger,1))*(1.8 if danger<=6 else .8)
 else:
  tar=np.argwhere(o.image[1]!=0)
  if len(tar):
   rel=(tar-10)[:,::-1];vv=rel[np.abs(rel).sum(1).argmin()];direction+=vv/max(1,np.abs(vv).max())*.40
 align=(DX*direction[0]+DY*direction[1])/np.where((DX!=0)&(DY!=0),1.4142,1)
 scr=align+np.minimum(4,reach)*.12-(reach==0)*(.45 if not stuck else 10)
 base=int(scr.argmax())
 if danger<=3 and o.legal[8] and reach[base]>=2:base+=8
 tags=[reach[base%8]==0,arms<=1 and reach[heading]<3,arms>=3,danger<=5]
 return base,tags,(reach,scr,danger,o.legal[8],heading)
def grid_edit(k,par,base):
 reach,scr,dist,jump,h=par;a=np.arange(8);turn=(a-h+8)%8
 # Four public response primitives: long clear run, left/right exit, emergency sprint.
 rank=scr*.32+np.minimum(reach,6)*.32
 if k in (1,2):rank=rank+np.where(np.isin(turn,([1,2,3] if k==1 else [5,6,7])),2.2,0)
 rank[reach==0]=-100
 i=int(rank.argmax());return i+8*int(k==3 and jump and dist<=7)
def dispatch_state(f):
 t,h,_,sl,w,n,b,_,flags=f.x
 return f.base,[h>=4 and n>0,sl<=2 and n>0,t<5 and n>0,t>=5 and n>0]
def roll(c,tape,pg=(),cap=None,trace=False):
 env=c[0];z=make(c,tape);lim=14 if env else 256;cap=lim if cap is None else min(lim,cap)
 hit=[[] for _ in pg];when=[-1]*4;sites=[None]*4;marked=[-1,-1];where=[None,None];log=[];trigger=[0]*4
 if not env:o=z.observe();head=0;prev=o.hero;stuck=False
 for t in range(cap):
  if env:
   f,_=z.inspect();b,tags=dispatch_state(f);site=t;key=list(f.x)
  else:
   b,tags,param=grid_state(o,head,prev,stuck,t);site=o.hero;key=[*site,b]
  for m,flag in enumerate(tags):
   if flag:trigger[m]+=1
   if flag and when[m]<0:when[m]=t;sites[m]=site
  a=b
  for j,(m,k) in enumerate(pg):
   if not tags[m]:continue
   q=k if env else grid_edit(k,param,b)
   if q!=b:
    a=q;hit[j].append([t,site]);break
  if env:
   z.override=(t,a);z.step();new=[not z.intact,not z.timely];done=not z.live
  else:
   prev=o.hero;o,fact=z.step(a);stuck=o.hero==prev;head=(a%8 if not stuck else (a+2)%8)
   new=[stuck,bool(param[0][head]<3 and tags[1] and param[2]<=5)];done=z.done
  for j,flag in enumerate(new):
   if flag and marked[j]<0:marked[j]=t;where[j]=site
  if trace:log.append([key,b,a,list(o.hero) if not env else list(z.trace[-1].at.x)])
  if done:break
 n=t+1;goal=None if not done else (int(z.finish().result) if env else int(fact.completed))
 y=None if not done else ([int(bool(goal&2)),int(bool(goal&1)),int(goal==3)] if env else [int(marked[0]<0),int(marked[1]<0),goal])
 return dict(y=y,n=n,when=when,trigger=trigger,marked=marked,where=where,hit=hit,log=log)
def signed(y):return float(np.dot(y,[.2,.2,.6]))
def compact(z):return {k:z[k] for k in ['y','n','when','trigger','marked','where','hit']}
def repair(o,p):
 return [i for i in (0,1) if not o['y'][2] and not p['y'][2] and o['marked'][i]>=0 and not o['y'][i] and p['y'][i]]
def quad(c,tape,p,q):
 if len(p)!=1 or len(q)!=2 or q[0]!=p[0] or q[1][0]==p[0][0]:return None
 zs=[roll(c,tape,pg,trace=not c[0] and j>=2) for j,pg in enumerate(((),p,q[1:],q))]
 for z in zs[2:]:
  z['bypass']=[bool(not c[0] and site is not None and all(tuple(l[0][:2])!=tuple(site) and tuple(l[3])!=tuple(site) for l in z['log'])) for site in zs[0]['where']]
 return [dict(compact(z),bypass=z.get('bypass',[False,False])) for z in zs]

