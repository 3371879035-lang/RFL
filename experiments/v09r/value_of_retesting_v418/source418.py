from pathlib import Path
import sys
F=Path(__file__).resolve().parent;Q=F.parent/'disconfirming_probe_v417';sys.path.insert(0,str(Q))
from core417 import *
from actor417 import ProbeNet
from exam417 import weights as weights417
from raw414 import steps
def world18(i,out,wire):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000*wire;cfg['starts'].update(practice=401141800000+ex,blind=402141800000+ex);cfg['seed']=41819733 if not wire else 41899173
 S,lib,ip,e,l=ev.sameC((cfg,out/'capture'),i,None);md,_=front(i)
 return cfg,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def rng18(i,k,w,wire,blind):return np.random.default_rng(4185718+i*8241293+(k=='T')*25463+w*823703+wire*72377+blind*1659023)
def compact(t):
 return [t['ids'][0],t['ids'][1],t['ids'][2]]

