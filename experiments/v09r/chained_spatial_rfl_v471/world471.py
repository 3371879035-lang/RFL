from region471 import route
import sys,os,time,hashlib,json,random,functools
from pathlib import Path
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parent/'unified_event_rfl_v468'))
import native468 as N
import numpy as np
W=N.W;dirs=W.DIR.astype(int);EMPTY=(-1,-1,-1)
splits={'wire':(2310,4),'warm':(2320,10000),'dev':(2330,1024),'fit':(2340,100000),'cal':(2350,128),'mech':(2360,128),'speed':(2370,64)}
def roots(s):b,n=splits[s];return range(b*10**12,b*10**12+n)
def put(f,x):
 with (D/f).open('x',encoding='utf8') as out:out.write(N.ar.js(x))
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def seed(*v):return N.ar.w.seed('471',*v)
def context(r,e=0,shift=0):return (int(r),e,shift)
def make(c,t):
 r,e,sh=c;ood=int(r//10**12 not in (2320,2340) and r%2==0)
 ep=4*((seed(r,'map')+sh)%(4 if ood else 8))+2*((seed(r,'mode')+sh)%2)+ood
 w=W.World(N.bank(),seed(r,e,'spawn'),'eval',ep);w.uniform=W.rng_for(seed(r,e,t),'innovations').random(w.uniform.shape);return w
def base(c):return (3 if seed(c[0],'incumbent')%2 else 0,*EMPTY)
def site_dist(a,b):return max(abs(a[0]-b[0]),abs(a[1]-b[1]))
def features(o,reach,h,d):
 ds=[(o.monster_positions[j]-o.hero)/10 if o.monster_visible[j] else np.zeros(2) for j in (0,1)]
 return [*(reach/7),*np.eye(8)[h],*ds[0],*ds[1],*o.monster_visible.astype(float),float(o.legal[8]),min(d,11)/11]
def roll(c,tape,p,cap=256,detail=False,receipt=False):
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
  o,f=z.step(a);stuck=o.hero==xy;head=(a+2)%8 if stuck else a%8
  if receipt:
   rel=[(int(o.monster_positions[j][0])-o.hero[0],int(o.monster_positions[j][1])-o.hero[1],1) if o.monster_visible[j] else (0,0,0) for j in (0,1)]
   spatial.append([*xy,*o.hero,a,int(tags[2]),int(tags[2] and dist>8),*rel[0],*rel[1],*reach,int(jump),int(dist)])
  es=[bool(dist<=8 and o.hero in path[-5:]),bool(any(o.monster_visible[j] and site_dist(o.hero,o.monster_positions[j])<=3 for j in (0,1)))]
  for i,x in enumerate(es):
   if x and ev[i] is None:ev[i]=xy;when[i]=t
  path.append(o.hero)
  if detail:actions.append(a)
  if z.done:break
 return dict(y=[int(ev[0] is None),int(ev[1] is None),int(f.completed)] if z.done else None,n=t+1,sites=keysites,ev=ev,when=when,path=path,actions=actions,routehit=routehit,localhit=localhit,heldsteps=heldsteps,spatial=spatial)
def trim(v):return {k:v[k] for k in ('y','n','ev','when','routehit','localhit','heldsteps')}
def repair(a,b):return a['y'][2]==b['y'][2]==0 and a['when'][0]>=0 and b['y'][0]==1 and b['n']>a['when'][0]
def menu(v):
 ss=v['sites'];before=[s for s in ss if s['t']< (v['when'][0] if v['when'][0]>=0 else v['n'])]
 # A finite set of concrete decision sites, not four global turn types.
 cand=[]
 for group in (before,ss):
  if group:
   for i in (-1,0,len(group)//2,len(group)//4,3*len(group)//4,1 if len(group)>1 else 0):
    if group[i] not in cand:cand.append(group[i])
 return cand[:8]
def hazards(z):
 if not z:return []
 s=z.get('spatial',[])
 if s:
  end=tuple(s[-1][2:4]);safe=next((tuple(row[:2]) for row in reversed(s) if row[6]),end)
  return list(dict.fromkeys([end,safe]))
 return list(dict.fromkeys([tuple(z['end'])] if 'end' in z else []))
def regions(v,ans):
 sources=hazards(v)+hazards(ans[1] if ans else None)
 return [(*xy,k) for xy in dict.fromkeys(sources) for k in (23,28,29,30,33)]
def routes(v):return [(*s['xy'],a+boost) for s in menu(v) for a in s['ex'] for boost in (0,8)]
def utility(v):return float(np.dot(v['y'],[.2,.15,.65]))
def quad(c,t,p,q,cache=None):
 if q[1]==-1 or p[1]>=0 or q[0]!=p[0]:return None
 cache={} if cache is None else cache
 def run(pg):
  if pg not in cache:cache[pg]=roll(c,t,pg)
  return cache[pg]
 old=base(c);z=[run(a) for a in (old,p,(old[0],*q[1:]),q)]
 site=z[0]['ev'][0];return [dict(trim(v),bypass=(site is not None and site not in v['path'])) for v in z]
def kind(z):
 if not z:return 0
 o,d,u,b=z
 if not repair(o,d) or not b['y'][2] or not(0<=u['routehit']<o['when'][0]) or not(0<=b['routehit']<o['when'][0]):return 0
 if not u['y'][2] and b['localhit']>=0 and b['routehit']<b['localhit']:return 1
 return 2 if u['y'][2] and u['bypass'] and b['bypass'] else 0

