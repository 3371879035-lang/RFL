from cache401 import P,OLD,feat,prep,j,put,utility,Trained
from policy401 import *
from plant400 import V,Session,pub
from rehearse400 import TapeSource
from types import SimpleNamespace
from random import Random
from dataclasses import replace
from collections import Counter
import gzip,json,io,hashlib
def ob(es):return list(es.ob())
class Lab:
 def __init__(self,W,C,k,z,b,phase,pan,model,f):
  self.W=W;self.C=C;self.k=k;self.z=z;self.b=b;self.ph=phase;self.pan=pan;self.old=model;self.f=f;self.ac=0;self.sid=0;self.ro={};self.re={};self.ct=Counter();self.stage='start'
 def log(self,*v):self.f.write(json.dumps([self.k,self.stage,*v],separators=(',',':'),allow_nan=False,default=lambda t:t.tolist())+'\n')
 def anchor(self,h,when,e=None,source=None):
  h=int(h);rt=int(self.z['ids'][h]);b=int(self.b[h]);g=int(self.z['g'][h]);legal=self.z['legal'][h];x=prep(self.z['x'][h],b,g,legal);e=int(self.old.early(x,b,legal,True) if e is None else e);s=Session(self.W,self.z,h,e);self.ac+=1;key=self.ac
  while s.e.live:
   t=len(s.sub);o=ob(s);X=feat(x,e,t,o,s.sub,s.did,s.o4[:9],self.old)
   if t==when or (when==0 and plegacy(X)<4):
    a=dict(id=key,h=h,rt=rt,b=b,g=g,x=x,e=e,cut=t,frame=o,req=list(s.sub),did=list(s.did),X=X);self.ct.update(prefixes=1,prefix_steps=len(s.sub));self.log('anchor',key,h,rt,b,g,e,when,t,o,list(s.sub),list(s.did),source);return a
   s.send(t,o[9],o)
  self.ct.update(prefixes=1,prefix_steps=len(s.sub));self.log('miss',key,h,rt,b,g,e,when,list(s.sub),list(s.did),source);return None
 def world(self,a,tape):
  if tape<0:return self.W
  key=a['id'],tape
  if key in self.ro:return self.ro[key]
  s=self.W.st.s.s.arena;C=self.C;rt=a['rt'];t=a['cut'];n=C['phases'][self.ph]//6;jj=self.pan
  reg=next(v for side in range(2) for l,v in enumerate(('A','B','C')) if C['starts'][self.ph]+side*C['side']+l*C['stride']+jj*n<=rt<C['starts'][self.ph]+side*C['side']+l*C['stride']+(jj+1)*n);orig=s.specs[rt];rr=Random(s.seed*1000003+rt);inlet=max(-1,min(3,{'A':-1,'B':2,'C':0}[reg]+rr.choice((-2,-1,0,0,1,2))));rs=(C['seed']+107*self.W.i)*100000000000000003+rt*104729+tape*65537+t*1009;rg=Random(rs);alt=tuple((rg.randrange(5)<(3 if inlet<=0 else 1),rg.randrange(5)<max(1,inlet),rg.randrange(8)==0) for _ in range(len(orig.disturbances)-t));spec=replace(orig,disturbances=(*orig.disturbances[:t],*alt));w=SimpleNamespace(st=SimpleNamespace(s=TapeSource(self.W.st.s,rt,spec)));self.ro[key]=w;self.log('tape',a['id'],tape,t,hashlib.sha256(repr(spec.disturbances).encode()).hexdigest(),list(alt));return w
 def record(self,a,tape,kind,plan,tag,end,tr,sub,dc,cards,ref=False):
  self.sid+=1;sid=self.sid;self.log('end',sid,a['id'],a['h'],a['rt'],tape,kind,plan,tag,end,tr,sub,dc,cards);self.ct.update(episodes=1,steps=len(tr),references=int(ref));return dict(id=sid,bit=end,tr=tr,sub=sub,dc=dc,cards=cards,steps=len(tr))
 def reference(self,a,tape):
  key=a['id'],tape
  if key in self.re:return self.re[key]
  w=self.world(a,tape);out=io.StringIO();v=V.Native(w,out).run(self.k,self.z,a['h'],'reference','reference')[0];raw=json.loads(out.getvalue().splitlines()[-1]);assert raw[0]=='finished' and v['bit']==raw[7];tr=raw[8];sub=raw[9]+[v[1] for v in tr[len(raw[9]):]];z=self.record(a,tape,'ref',None,'ref',v['bit'],tr,sub,None,[],True);self.re[key]=z;return z
 def roll(self,a,tape,kind,plan,chain,tag):
  # plan for fixed: [clock, request] or [-1,-1]. For option: slot 0..5; option WAIT is one actual tick then chain from depth zero.
  w=self.world(a,tape);s=Session(w,self.z,a['h'],a['e']);cut=a['cut'];depth=0;done=False;dc=None;cards=[];matched=False;self.log('begin',a['id'],tape,kind,plan,tag,chain.name if chain is not None else None)
  while s.e.live:
   t=len(s.sub);o=ob(s);act=int(o[9])
   if t==cut:assert o==a['frame'] and s.sub==a['req'] and s.did==a['did'];matched=True
   if t>=cut and not done:
    if kind=='fixed':
     if t==plan[0]:act=int(plan[1]);done=True;dc=[t,act]
    else:
     if kind=='option' and t==cut:
      op=int(plan)
     else:
      X=feat(a['x'],a['e'],t,o,s.sub,s.did,s.o4[:9],self.old);op=int(chain.step(X,depth));cards.append([t,depth,op]);depth+=int(op==WAIT)
     if op<4:
      assert op!=o[9];act=op;done=True;dc=[t,act]
     elif op==CLOSE:done=True
   s.send(t,act,o)
  assert matched;end=s.e.finish();tr=pub(end);assert s.did==[z[2] for z in tr];return self.record(a,tape,kind,plan,tag,int(end.result),tr,s.sub,dc,cards)
 def slate(self,a,tape,chain,tag,dense=False):
  ref=self.reference(a,tape);cc=self.roll(a,tape,'option',4,chain,tag+'/C');tr=cc['tr'];cut=a['cut'];g=a['g'];u=lambda z:utility(ref['bit'],z['bit'],g);base=u(cc);arms=[None]*6;arms[4]=cc;arms[a['frame'][9]]=cc;arms[5]=self.roll(a,tape,'option',5,chain,tag+'/W')
  for q in range(4):
   if arms[q] is None:arms[q]=self.roll(a,tape,'option',q,chain,tag+'/I'+str(q))
  Y=np.array([u(z) for z in arms],int);ids=[z['id'] for z in arms];self.log('slate',a['id'],tape,ref['id'],ids,Y.tolist(),tag);D=None
  if dense:
   RR=[];did=[v[2] for v in tr];meta=[]
   for t in range(cut,len(tr)):
    row=[cc if q==tr[t][1] else arms[q] if t==cut else self.roll(a,tape,'fixed',[t,q],None,tag+'/future') for q in range(4)];end=[z['bit'] for z in row];lag=[]
    for z in row:
     assert z['tr'][:t]==tr[:t] and z['tr'][t][:2]==tr[t][:2];v=next((j-t for j,(x,y) in enumerate(zip(z['tr'],tr)) if x[2]!=y[2]),-1);assert v>=0 or (z['tr']==tr and z['bit']==cc['bit']);lag.append(v)
    X=feat(a['x'],a['e'],t,tr[t][0]+[tr[t][1]],cc['sub'][:t],did[:t],tr[4][0],self.old);RR.append((X,end,lag,[self.pan,a['rt'],a['b'],a['e'],g,t,tr[t][1],ref['bit'],cc['bit']]));meta.append([r['id'] for r in row])
   D=dict(zip(('X','end','lag','keys'),[np.stack(v) for v in zip(*RR)]));self.log('dense',a['id'],tape,ref['id'],cc['id'],meta)
  return dict(Y=Y,ids=ids,arms=arms,ref=ref,base=base,D=D)
 def yoke(self,a,tape,other,tag):
  dc=other['dc'];return self.roll(a,tape,'fixed',dc if dc is not None else [-1,-1],None,tag)

