from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'disagreement_inquiry_v421'))
from source421 import *
from exam421 import book as book421,weights as weights421,loader
P22=Path(__file__).resolve().parent;V21=P22.parent/'disagreement_inquiry_v421'
def world22(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];d=5000000000*int(wire);c['starts'].update(practice=621142200000+d,blind=622142200000+d);c['seed']=42273931 if wire else 42284501
 S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
