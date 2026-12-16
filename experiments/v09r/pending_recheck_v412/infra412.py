from pathlib import Path
import sys
P=Path(__file__).resolve().parent;OLD=P.parent/'challenger_practice_v411';sys.path.insert(0,str(OLD))
from infra411 import source,ev,read,dump,sha,np,Counter,ProcessPoolExecutor,gzip,json,time,modes,Context,Question,samekeep
from policy411 import weights
from audit407 import reconstruct,nsteps
from history409 import rfeat
from learner407 import design
FROZEN=OLD/'practice1'/'freeze.npz'
def front(i):
 assert sha(FROZEN)=='e3f56e351222d27b7ffbe0c2e681c2bed7f00dffab99c7490d35e94712fed0d2'
 return {k:source(i,k) for k in 'UT'},weights(FROZEN)['full']
def world(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000 if wire else 0;c['starts'].update(practice=141141200000+ex,blind=142141200000+ex);c['seed']=4123837 if wire else 4126547
 W,lib,ip,early,late=ev.sameC((c,out/'capture'),i,None);return c,W,lib,ip,early,late
def make(name):
 o=P/name;o.mkdir();(o/'capture').mkdir();return o
def rng_for(i,k,ph,w,wire):return np.random.default_rng(412871+i*49700291+(k=='T')*88637+(ph=='blind')*118456897+w*59069+int(wire)*34865081)
class Board(ev.Board):
 def __init__(self,*a):super().__init__(*a);self.visible={}
 def log(self,tag,*args):
  super().log(tag,*args)
  if tag=='episode':self.visible[args[0]]=args[6]
  if tag=='edit':self.visible[args[0]]=args[9]
def do1(E,tr,md,W,r,trip):
 ct=Context(tr,r['g'],r['opts'],*md);q=ct.q;h=r['h']
 E.stage='issue_q';E.log('q412',h,q);E.stage='probe';f=trip(0,[q]);o=f['y'][q];s,_=ct.first(o)
 E.stage='issue_s';E.log('s412',h,s);E.stage='second';ss=trip(1,[s]);v=ss['y'][s]
 h0=Question(ct,o,v);scores=h0.score(W,'full');b=h0.pick(scores)
 r.update(q=q,s=s,b0=b,first_test=f,second_test=ss)
 return ct,h0,scores
def setup(i,out,wire):
 c,W,lib,ip,e,l=world(i,out,wire);md,head=front(i);L={k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:ev.oldmodel(i,k) for k in 'UT'}
 return c,W,lib,ip,e,l,md,head,L,prev
