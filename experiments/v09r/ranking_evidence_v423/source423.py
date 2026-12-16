from pathlib import Path
import sys
P23=Path(__file__).resolve().parent
sys.path.insert(0,str(P23.parent/'conditional_hypothesis_v422'))
from source422 import *
from exam422 import fitted,public_batch,lottery,pay
from parent422 import parents,issue,D
from actor422 import Bank,features,apply,format_rule
from public422 import process
def world23(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];d=5000000000*int(wire);c['starts'].update(practice=661142300000+d,blind=662142300000+d);c['seed']=42389107 if wire else 42383311
 S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
