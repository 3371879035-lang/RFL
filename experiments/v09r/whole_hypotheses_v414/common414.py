from pathlib import Path
import os,sys
for a in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[a]='1'
H=Path(__file__).resolve().parent;prevroot=H.parent/'pending_recheck_v412';sys.path.insert(0,str(prevroot))
from infra412 import ev,Board,front,Context,Question,samekeep,read,dump,sha,np,Counter,ProcessPoolExecutor,json,gzip,time
from native_component403 import Session,pub,pid
from features414 import programs,encode,symbol
def seed(i,k,w,wire,phase,salt=0):return 4143297+i*26951399+(k=='T')*13799+w*104729+wire*590021+(phase=='blind')*6700417+salt
def setup(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000 if wire else 0;c['starts'].update(practice=181141400000+ex,blind=182141400000+ex);c['seed']=4148971 if wire else 4141223
 S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,head=front(i)
 return c,S,lib,ip,e,l,md,head,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def ordinary(E,L,z,h,old,rng):
 vv=E.start(h);c=L.task(z['x'][h],vv['b'],vv['g'],vv['legal']);ep,bn,g=c.base.ep,c.st.b,c.st.g
 E.stage='ordinary';E.log('issue_B',h,bn,ev.codes(ep.menu));bo=E.play(h,-1,ep.menu[bn]);rf=E.ref(h,-1)
 r=dict(h=h,rt=vv['rt'],g=g,bn=bn,first=[bo['sid'],rf['sid']],failed=not bool(bo['bit']&g))
 if not r['failed']:return r,None
 base=old.slate(bo['tr'],bo['sub'],g,vv['legal'],rng);other=[tuple(x) for x in ev.options(bo,vv['legal']) if tuple(x) not in set(map(tuple,base))]
 if len(base)!=4 or len(other)<2:return r,None
 opts=list(map(tuple,base))+[other[int(i)] for i in rng.choice(len(other),2,replace=False)];assert len(set(opts))==6
 r['opts']=opts;E.stage='offer';E.log('slate',h,opts);return r,(bo,ep)
def combined(E,h,t,ep,bn,rules):
 # Execute the actual underlying controller, changing requests only when a clause fires in this run.
 stream=ep.enact(bn);rules=dict((int(tm),(int(src),int(dst))) for tm,src,dst in rules);checks=[]
 def edit(tm,request):
  q=int(request)
  if tm not in rules:return q
  src,dst=rules[tm];a=dst if q==src else q;checks.append([tm,q,a]);return a
 early=edit(4,stream.early);assert E.start(h)['legal'][early]
 s=Session(E.world(E.start(h),t),E.z,h,int(early))
 while s.e.live:
  tm=len(s.sub);ob=list(s.ob());rq=stream.next(tm,ob,s.sub,s.did,s.o4[:9]);s.send(tm,edit(tm,rq),ob)
 end=s.e.finish();tr=pub(end);E.sid+=1;v=dict(sid=E.sid,bit=int(end.result),tr=tr,sub=list(s.sub))
 E.log('whole',E.sid,h,t,pid(ep.menu[bn]),[[tm,*op] for tm,op in rules.items()],checks,v['bit'],tr,s.sub);E.ct.update(episodes=1,steps=len(tr),whole_programs=1)
 return v,[tm for tm,q,b in checks if q!=b]
def cls(base,edit,hits):
 if not hits:return 0
 def loc(tr,t):return [x[0][1:9] for x in tr[t+1:t+4]]
 if any(loc(base['tr'],t)!=loc(edit['tr'],t) for t in hits):return 3
 if any([x[2] for x in base['tr'][t:t+3]]!=[x[2] for x in edit['tr'][t:t+3]] for t in hits):return 2
 return 1
class Job:
 def __init__(self,E,r,pack,md):
  self.E=E;self.r=r;bo,self.ep=pack;self.tr=bo['tr'];self.opts=r['opts'];self.ps=programs(self.opts);self.ct=Context(self.tr,r['g'],self.opts,*md);self.q=int(self.ct.q)
 def tour(self,t,choices):
  E,r,ep=self.E,self.r,self.ep;h,bn,g=r['h'],r['bn'],r['g']
  b=E.play(h,t,ep.menu[bn]);ref=E.ref(h,t);ids={};ys={};fire={}
  for j in sorted(set(map(int,choices))):
   p=self.ps[j];rules=[self.opts[a] for a in p]
   if len(p)==1:
    tm,src,dst=rules[0];v=ev.xrun(E,h,t,ep,bn,tm,src,dst);y=ev.effect(b,v,ref,g,rules[0]);hits=[tm] if tm<len(b['sub']) and b['sub'][tm]==src else []
   else:
    v,hits=combined(E,h,t,ep,bn,rules);y=[cls(b,v,hits),int(ev.u(ev.facts(ref['bit'],v['bit'],g))-ev.u(ev.facts(ref['bit'],b['bit'],g))),int(bool(v['bit']&g))-int(bool(b['bit']&g))]
   ids[j]=v['sid'];ys[j]=y;fire[j]=hits
  return dict(ids=[b['sid'],ref['sid'],ids],y=ys,fire=fire)
def begin(out):
 out.mkdir();(out/'capture').mkdir()

