from pathlib import Path
import sys
P=Path(__file__).resolve().parent; V20=P.parent/'feedback_revision_v420';sys.path.insert(0,str(V20))
from source420 import *
P=Path(__file__).resolve().parent;V20=P.parent/'feedback_revision_v420'
def world(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];d=5000000000*int(wire);c['starts'].update(practice=581142100000+d,blind=582142100000+d);c['seed']=42199711 if wire else 42138031
 S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
