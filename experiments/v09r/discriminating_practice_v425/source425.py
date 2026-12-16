from pathlib import Path
import sys,os
for nm in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[nm]='1'
P25=Path(__file__).resolve().parent
sys.path.insert(0,str(P25.parent/'receipt_innovation_v424'))
from source424 import *
from card424 import loadall
from dispute424 import initial as initial424,test5 as test5424
from public422 import key_input,FN
def world425(i,o,wire):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];d=5000000000*int(wire);cfg['starts'].update(practice=781142500000+d,blind=782142500000+d);cfg['seed']=42527411 if not wire else 42593177;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i);return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
