from pathlib import Path
import sys,json,gzip
from collections import Counter
P=Path(__file__).resolve().parent;LAST=P.parent/'competing_experiments_v399';sys.path.insert(0,str(LAST))
from study399 import V,Session,Rig,openat,FeedbackPolicy,FeedbackProgram,OLD,BASE,pbest,K
from policy399 import Investigator
from arena388i2 import pub
from learner400 import *
def j(p):return json.loads(p.read_bytes())
def put(p,d):
 with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda v:v.tolist())
def u(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def st(tr,req,t):
 if t>=len(tr):return state(None,0,0,0,[])
 return state(tr[t][0]+[tr[t][1]],tr[t-1][2],tr[4][2],req[t-1],np.array(tr[4][0]))
def current(s):
 return state(s.ob(),s.did[-1],s.did[4],s.sub[-1],np.array(s.o4[:9])) if s.e.live else state(None,0,0,0,[])
class Env:
 def __init__(self,W,k,z,b,raw,rf):
  self.W,self.k,self.z,self.b,self.raw=W,k,z,b,raw;self.refs={};self.nr=V.Native(W,rf);self.cache={};self.recs={};self.count=Counter();self.stage='init'
 def phase(self,s):self.stage=s;V.write(self.raw,['phase',self.k,s])
 def log(self,tag,*xs):V.write(self.raw,[tag,self.k,self.stage,*xs])
 def x(self,h):return prep(self.z['x'][h],int(self.b[h]),int(self.z['g'][h]),self.z['legal'][h])
 def ref(self,h):
  if h not in self.refs:self.refs[h]=self.nr.run(self.k,self.z,h,'reference','reference')[0]
  return self.refs[h]
 def val(self,h,rid):return u(self.ref(h)['bit'],self.recs[rid]['end'],int(self.z['g'][h]))
 def save(self,h,e,tag,s,details,shadow):
  ret=s.e.finish();tr=pub(ret);rid=len(self.recs)+1;assert s.did==[t[2] for t in tr] and s.sub[4]==e;v=dict(id=rid,end=int(ret.result),tr=tr,sub=s.sub,h=h,e=e);self.recs[rid]=v;self.count.update(runs=1,steps=len(tr));self.log('finish',rid,h,int(self.z['ids'][h]),e,tag,int(ret.result),tr,s.sub,details)
  if shadow is not None:
   self.count.update(shadows=1,shadow_steps=len(shadow.sub));self.log('shadow',rid,h,shadow.sub,shadow.did)
  return rid
 def force(self,h,e,t=-1,a=-1):
  assert self.z['legal'][h,e]
  ky=(h,e,t,a)
  if ky in self.cache:return self.cache[ky]
  if t>=5:
   orig=self.recs[self.force(h,e)]['tr']
   if t>=len(orig) or orig[t][1]==a:self.cache[ky]=self.force(h,e);return self.cache[ky]
  s=Session(self.W,self.z,h,int(e))
  while s.e.live:
   ix=len(s.sub);ob=s.ob();s.send(ix,a if ix==t else ob[9],ob)
  rid=self.save(h,e,['fixed',t,a],s,[],None);self.cache[ky]=rid;return rid
 def choose_early(self,h,name,model):
  b=int(self.b[h])
  if name in ('native','one_late','old398','old399'):return b
  return model.early(self.x(h),b,self.z['legal'][h],full=name!='early')
 def play(self,h,name,model,tag,early=None,static=None,old=None):
  b=int(self.b[h]);x=self.x(h);e=self.choose_early(h,name,model) if early is None else int(early);assert self.z['legal'][h,e];self.log('program',h,int(self.z['ids'][h]),tag,name,e,static)
  s=Session(self.W,self.z,h,e);is_shadow=name in ('shadow','mask','firstdiv');side=Session(self.W,self.z,h,b) if is_shadow else None;decision=None;cards=[];closed=False
  while s.e.live:
   t=len(s.sub);o=s.ob();a=-1
   if static is not None:
    if t==static[0]:a=static[1]
   elif name in ('old398','old399'):
    if t==5:a=old
   elif not closed and name not in ('native','early','first_only'):
    m=0 if name=='open' else 2 if name in ('shadow','firstdiv') else 1;own=current(s);other=current(side) if side is not None else np.zeros(LIVE,'f');xx=design(x,e,t,own,other,m);y=model.late(xx);aa,v,w=model.option(y)
    # First divergence uses observable state, nominal or delivered; difference in our own requested action alone is NOT a divergence.
    ob2=side.ob() if side is not None and side.e.live else None;diff=(o!=ob2 or s.did[-1]!=side.did[-1]) if side is not None else False
    if name=='firstdiv':
     if diff:closed=True;a=aa if v>1e-8 else -1
    else:a=aa if v>max(0,w)+1e-8 else -1
    cards.append([t,o,s.sub[-1],s.did[-1],ob2,side.did[-1] if side is not None else None,int(aa),float(v),float(w),int(a),bool(diff)])
   if a>=0 and decision is None:
    self.log('issue',h,tag,t,o,int(a));decision=[t,int(a)];closed=True
   if side is not None and not closed and side.e.live:
    obs=side.ob();side.send(len(side.sub),obs[9],obs)
   s.send(t,a if a>=0 else o[9],o)
  rid=self.save(h,e,['program',tag,name,decision],s,cards,side);return dict(id=rid,e=e,late=decision,shadow_steps=len(side.sub) if side is not None else 0)
class Predecessor:
 def __init__(self,i):
  self.i=i;self.t={k:V.Think(i,k,V.js(V.PRE/'fork2/start.json')['cfg']) for k in K};self.v={k:V.Route396(self.t[k],i,k,'ordinary') for k in K};self.h={k:FeedbackPolicy(OLD/'second2'/str(i),k).later for k in K};self.r={k:FeedbackProgram(BASE/'program1/portable'/str(i)/k) for k in K};self.bank={k:Investigator(LAST/'run1'/str(i)/'last.pt',k).bank for k in K}
 def decisions(self,W,k,z,b,rules,ids,fl,rf):
  from model399 import marginal,pick
  f=Rig(W,k,z,b,rules,self.t[k],self.v[k],fl,rf);dr=openat(f,self.h[k],z,b,ids);B=self.bank[k];out={}
  for h,p in dr.items():
   a=f.p[h,int(b[h])];n=a['nat']
   if n<0:out[h]=dict(old398=-1,old399=-1);continue
   nb=pbest(p['p']['value']);pn=n if nb==5 else int(nb);oo=self.r[k].late(b[h],int(z['g'][h]),p['x'],a['resp'],pn);vv=marginal(B.delta(n,int(z['g'][h])),B.weight(p['x']))@np.arange(-2,3);out[h]=dict(old398=int(n if oo==4 else oo),old399=int(pick(vv,n)))
  return out,sum(len(s.sub) for s in f.ss.values() if s is not None)
