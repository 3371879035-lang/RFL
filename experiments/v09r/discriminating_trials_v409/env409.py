from pathlib import Path
import sys,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
P=Path(__file__).resolve().parent;V8=P.parent/'practice_allocation_v408';V7=P.parent/'sleep_lessons_v407';sys.path[:0]=[str(V8/'leave_decision'),str(V8),str(V7)]
from run408 import sameC,V,Board,S4,xrun,codes,put,j,np,facts,u,Learner,V5,effect,model,sha
from portable408 import Policy
from leave408 import Gate
from learner407 import design
from propose406 import options
from history409 import record,symbol
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time,gzip,json
def oldmodel(i,k):
 return Policy(V8/'feedback408',i,k)
def setup(i,out,wire):
 cfg=j(S4/'run1'/'start.json')['cfg'];b=95140900000 if wire else 91140900000
 cfg['starts'].update(practice=b,trial=b+1000000000,blind=b+2000000000);cfg['seed']=409713 if wire else 409921
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);return cfg,W,lib,ip,early,late
def genrng(i,k,phase,w,wire):
 return np.random.default_rng((1499821 if wire else 18394419)+i*3547999+(k=='T')*9119+int(w)*61051+{'practice':0,'trial':35899219,'blind':740193819}[phase])
def ordinary(E,L,z,h,op,rng):
 vv=E.start(h);c=L.task(z['x'][h],vv['b'],vv['g'],vv['legal']);ep,bn,g=c.base.ep,c.st.b,c.st.g
 E.stage='ordinary';E.log('issue_B',h,bn,codes(ep.menu));bo=E.play(h,-1,ep.menu[bn]);rf=E.ref(h,-1)
 r=dict(h=h,rt=vv['rt'],g=g,bn=bn,first=[bo['sid'],rf['sid']],failed=not bool(bo['bit']&g))
 if not r['failed']:return r,None
 base=op.slate(bo['tr'],bo['sub'],g,vv['legal'],rng);total=options(bo,vv['legal']);other=[tuple(x) for x in total if tuple(x) not in set(map(tuple,base))]
 if len(base)!=4 or len(other)<2:return r,None
 opts=list(map(tuple,base))+[other[int(i)] for i in rng.choice(len(other),2,replace=False)]
 r['opts']=opts;E.stage='offer';E.log('slate',h,opts)
 def trip(t,which):
  b=E.play(h,t,ep.menu[bn]);ref=E.ref(h,t);ys={};ids={}
  for a in sorted(set(map(int,which))):
   e=xrun(E,h,t,ep,bn,*opts[a]);ids[a]=e['sid'];ys[a]=effect(b,e,ref,g,opts[a])
  return dict(ids=[b['sid'],ref['sid'],ids],y=ys,base=[int(bool(b['bit']&g)),float(u(facts(ref['bit'],b['bit'],g)))])
 return r,(bo['tr'],trip)
def openout(name):
 out=P/name;out.mkdir();(out/'models').mkdir();(out/'capture').mkdir();return out

