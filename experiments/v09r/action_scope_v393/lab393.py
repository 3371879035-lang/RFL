"""One-session ordinary service, and a distinct resettable paid laboratory. States from the other branch never enter the actor."""
from ground393 import *
from scopes393 import Program
from arena389 import pub
def init_views(st,k,sites,sel,md,f):
 z=sites[k];ab,_,pre=st.candidates(k,z);role,u=orient(z['ids'],pre,*md,st.i);q=dict(ids=z['ids'][sel],g=z['g'][sel],ab=ab[sel],pre=pre[sel],role=role[sel],u=u[sel],ky=np.array(z['ky'],int)[sel],O=np.array(z['O'],int)[sel],Q=np.array(z['Q'],int)[sel],A=np.array(z['A'],int)[sel]);q['ch'],q['p0'],q['px']=earlier(f,q['pre'],q['u']);return q
def sx_view(f,md,z,obs,nom,reach,hp,slot):
 raw,inc=extract(z['pre'][hp],obs,reach,nom,z['role'][hp],slot,*md);xx,base,menu,pz=view(f,raw,z['g'][hp],inc,z['ch'][hp],z['p0'][hp],slot);return xx,base,menu,pz,inc
class Lab:
 def __init__(self,st,fh):
  self.st=st;self.fh=fh;self.s=st.s;self.pre={};self.route={};self.cost=Counter()
 def prefix(self,key):
  if key not in self.pre:
   o,ss,xe=self.s.open_prefix(key[0],key[1:]);assert len(ss)==len(xe)==4;self.pre[key]=o,ss,xe;write(self.fh,['prefix',key,o,ss,xe]);self.cost['physical_preview_steps']+=len(ss)
  return self.pre[key]
 def terminal(self,key):
  if key not in self.route:
   b,tr,rc=self.s.factorial_route(key[0],key[1:]);assert 4<=len(tr)<=14
   if key[:-1] in self.pre:
    o,ss,xe=self.pre[key[:-1]];assert o[:4]==[v[0]+[v[1]] for v in tr[:4]] and ss==[v[1] for v in rc[:4]] and xe==[v[2] for v in rc[:4]]
    if len(o)==5:assert rc[4][1]==(o[-1][9] if key[-1]<0 else key[-1]) and tr[4][0]+[tr[4][1]]==o[-1]
   self.route[key]=int(b),len(tr);write(self.fh,['terminal',key,int(b),tr,rc]);self.cost['physical_terminal_steps']+=len(tr);self.cost['physical_routes']+=1
  return self.route[key]
 def scout(self,z,f,md,ps):
  n=len(z['ids']);obs=np.zeros((n,2,len(LIVE_NAMES)),np.float32);ok=np.zeros((n,2),bool);nom=np.full((n,2),-1,int);xx=np.zeros((n,2,len(BASIS)),np.float32);b=np.full((n,2),-1,int);inc=b.copy();menu=np.ones((n,2,4),bool)
  for h,slots in enumerate(ps):
   for p in slots:
    key=tuple(map(int,z['ky'][h]))+(int(z['ab'][h,p]),);o,ss,ee=self.prefix(key);assert o[:4]==z['O'][h].tolist() and ss[:3]==z['Q'][h].tolist() and ee[:3]==z['A'][h].tolist()
    if len(o)==5:ok[h,p]=True;nom[h,p]=o[-1][9];obs[h,p]=livefeatures(o[3],o[4],ss[-1],ee[-1])
  for p in (0,1):
   h=np.where(ok[:,p])[0];slot=np.full(len(h),p)
   if len(h):
    X,B0,Mg,_,cc=sx_view(f,md,z,obs[h],nom[h],ok[h],h,slot);xx[h,p]=X;b[h,p]=B0;menu[h,p]=Mg;inc[h,p]=cc
  return dict(xx=xx,base=b,menu=menu,reach=ok,nom=nom,inc=inc)
 def buy(self,z,ss,h,pairs):
  ky=tuple(map(int,z['ky'][h]));ab=z['ab'][h];ref=ky+(int(ab[0]),-1);B,st=self.terminal(ref);paid={ref:(B,st)};bits=np.full((2,4),-1,int);ended={}
  for p,aa in pairs.items():
   pref=ky+(int(ab[p]),);nom=ss['nom'][h,p]
   if ss['reach'][h,p]:
    for a in set(map(int,aa)):
     assert 0<=a<4;key=pref+(-1 if a==nom else a,);bb,sz=self.terminal(key);paid[key]=(bb,sz);bits[p,a]=bb
   else:
    assert pref in self.pre and len(self.pre[pref][0])==4;key=pref+(-1,);bb,sz=self.terminal(key);paid[key]=(bb,sz);ended[str(p)]=bb
  pack=dict(h=int(h),root=int(z['ids'][h]),g=int(z['g'][h]),B=int(B),bt=bits.tolist(),ended=ended,bill=sum(q[1] for q in paid.values()),nr=len(paid),keys=[list(key) for key in paid]);return pack
def outcomes(v):
 z=np.array(v['bt']);y=yscore(v['B'],z,v['g']).astype(float);y[z<0]=np.nan
 # If a first route already ended, this is a single observed terminal; no late action is ever eligible or fitted.
 for p,bb in v['ended'].items():y[int(p),:]=yscore(v['B'],bb,v['g'])
 return y
def ordinary(st,k,z,h,mod,f,md,log,ar):
 root=int(z['ids'][h]);g=int(z['g'][h]);p=int(mod.first(z['px'][h:h+1],z['p0'][h:h+1])[0]);ky=tuple(map(int,z['ky'][h]));ep=B.p.Port(*st.s.native_args(root),when=-1,move=None);O=[];sub=[];ex=[];tag=[k,int(h),ar,root]
 def ob():a,n=ep.public();return [*a,int(n)]
 def step(t,req):
  raw=O[-1][9];a=raw if req<0 else req;ep.when=t;ep.move=None if a==raw else a;ep.step();q=ep.receipt;assert q['submitted']==a and q['executed']==ep.trace[-1].at.action;sub.append(int(a));ex.append(int(q['executed']))
 for t,a in enumerate(ky[1:]):O.append(ob());step(t,a)
 O.append(ob());assert O==z['O'][h].tolist() and sub==z['Q'][h].tolist() and ex==z['A'][h].tolist()
 write(log,[tag,'first',p,int(z['ab'][h,p]),O[-1]]);step(3,int(z['ab'][h,p]));ac=-1;mem=None
 if ep.live:
  O.append(ob());ov=np.zeros((1,2,len(LIVE_NAMES)),np.float32);nm=np.full((1,2),-1,int);ok=np.zeros((1,2),bool);ok[0,p]=True;nm[0,p]=O[-1][9];ov[0,p]=livefeatures(O[3],O[4],sub[3],ex[3]);X,base,M,P,inc=sx_view(f,md,z,ov,nm,ok,np.array([h]),np.array([p]));fore=mod.predict(X,base,M);ac=int(fore['action'][0]);prob=P[0,ac];write(log,[tag,'response',sub[3],ex[3],O[-1],int(base[0]),ac,prob.tolist(),fore['leaf'][0,ac].tolist()]);step(4,ac)
 te=ep.finish();bb=int(te.result);tr=pub(te);write(log,[tag,'observed',bb,len(tr),tr,sub,ex])
 if ac>=0:mem=(X[0].copy(),bool((bb&g)==0),float(1-prob[bb]),root)
 return dict(root=root,p=p,a=ac,bits=bb,steps=len(tr),g=g),mem
