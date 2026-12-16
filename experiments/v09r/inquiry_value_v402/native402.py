from pathlib import Path
import sys,io,gzip,json,pickle
from collections import Counter
P=Path(__file__).resolve().parent;A401=P.parent/'practice_to_revise_v401';sys.path.insert(0,str(A401))
from plant401 import Lab,V,Session,pub,OLD,Trained,feat,prep
from program402 import *
def j(p):return json.loads(p.read_bytes())
def put(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=lambda a:a.tolist())
def codes(m):return [list(pid(v)) for v in m]
class Board(Lab):
 def __init__(self,W,C,k,z,b,ph,w,early,late,fh):
  super().__init__(W,C,k,z,b,ph,w,early,fh);self.late=late;self.cache={};self.ctx={}
 def start(self,h):
  h=int(h)
  if h not in self.ctx:
   g=int(self.z['g'][h]);b=int(self.b[h]);legal=self.z['legal'][h];x=prep(self.z['x'][h],b,g,legal);e=int(self.old.early(x,b,legal,True));a=dict(id=h,h=h,rt=int(self.z['ids'][h]),g=g,b=b,legal=legal,x=x,e=e,cut=4);self.ctx[h]=a;self.log('context',h,a['rt'],g,b,e,legal)
  return self.ctx[h]
 def ref(self,h,t):
  a=self.start(h);ky=h,t
  if ky in self.re:return self.re[ky]
  out=io.StringIO();z=V.Native(self.world(a,t),out).run(self.k,self.z,h,'reference','reference')[0];raw=json.loads(out.getvalue().splitlines()[-1]);assert z['bit']==raw[7];self.sid+=1;v=dict(sid=self.sid,bit=z['bit'],tr=raw[8]);self.log('ref',self.sid,h,t,raw);self.re[ky]=v;self.ct.update(episodes=1,steps=len(raw[8]),refs=1);return v
 def play(self,h,t,scheme,fixed=None):
  a=self.start(h);ky=h,t,pid(scheme),fixed
  if ky in self.cache:return self.cache[ky]
  e,l=scheme;assert a['legal'][e];s=Session(self.world(a,t),self.z,h,e);closed=(l==0 and fixed is None);depth=0;dc=None;read=[]
  while s.e.live:
   tm=len(s.sub);ob=list(s.ob());req=int(ob[9])
   if not closed:
    if fixed is not None:
     if tm==fixed[0]:req=fixed[1];dc=[tm,req];closed=True
    else:
     X=feat(a['x'],e,tm,ob,s.sub,s.did,s.o4[:9],self.old)
     if l==1:
      op=int(self.late.step(X,depth));read.append([tm,op]);depth+=int(op==5)
      if op!=5:
       closed=True
       if op<4:req=op;dc=[tm,req]
     else:
      op=int(l.action(X,req));read.append([tm,op])
      if op>=0:req=op;dc=[tm,req];closed=True
   s.send(tm,req,ob)
  y=s.e.finish();tr=pub(y);assert tr[4][0]+[tr[4][1]]==self.z['o4'][h].tolist() and s.sub[4]==e and s.did==[o[2] for o in tr]
  self.sid+=1;v=dict(sid=self.sid,bit=int(y.result),tr=tr,sub=list(s.sub),dc=dc);self.cache[ky]=v;self.ct.update(episodes=1,steps=len(tr));self.log('episode',self.sid,h,t,pid(scheme),fixed,v['bit'],tr,s.sub,dc,read);return v
 def slate(self,h,t,menu,which):
  ref=self.ref(h,t);zs={int(i):self.play(h,t,menu[int(i)]) for i in which};g=self.start(h)['g'];return {i:(totalu(ref['bit'],v['bit'],g),v['sid']) for i,v in zs.items()},ref['sid']
 def paths(self,h,t,menu):
  a,r=self.slate(h,t,menu,range(len(menu)));return np.array([a[i][0] for i in range(len(menu))]),[r,*[a[i][1] for i in range(len(menu))]]
def cold(E,L,h,policy):
 a=E.start(h);return policy.choose(a['x'],a['b'],a['e'],a['legal'])
def generate(a,L):return L.gen.menu(a['x'],a['b'],a['e'],a['legal'])
def sameC(root,i,k):
 W=V.World(i,root[0],root[1]);laws=j(V.LAST/'app1'/str(i)/'library.json');ip={k:V.init394(i,k)['augmented'] for k in 'UT'};early={k:Trained.load(OLD/'run2/portable'/str(i)/k,'live').model for k in 'UT'};late={}
 for kk in 'UT':
  with (A401/'run1'/str(i)/(kk+'_last.pkl')).open('rb') as f:late[kk]=pickle.load(f)['inc']
 return W,laws,ip,early,late
