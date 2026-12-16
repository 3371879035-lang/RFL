from pathlib import Path
import sys,os
for s in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[s]='1'
P=Path(__file__).resolve().parent;A=P.parent/'pending_recheck_v412';sys.path.insert(0,str(A))
from infra412 import ev,Board,front,do1,design,read,dump,sha,np,Counter,ProcessPoolExecutor,gzip,json,time
from decision411 import samekeep
from infra410 import traces
def rng(i,k,w,wire,salt):
 return np.random.default_rng(4130193+i*23000279+(k=='T')*9419+w*25471+int(wire)*21911303+salt)
def world(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000 if wire else 0;c['starts'].update(practice=151141300000+ex,blind=152141300000+ex);c['seed']=4133677 if wire else 4139173
 W,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,w=front(i)
 return c,W,lib,ip,e,l,md,w,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}

