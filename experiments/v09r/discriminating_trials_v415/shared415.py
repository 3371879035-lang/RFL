from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent; OLD=ROOT.parent/'whole_hypotheses_v414';sys.path.insert(0,str(OLD))
from common414 import *
from actor414 import DU,Actor,plan,observe
def world415(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000 if wire else 0;c['starts'].update(practice=231141500000+ex,blind=232141500000+ex);c['seed']=41553031 if wire else 41510243
 S,lb,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,head=front(i)
 return c,S,lb,ip,e,l,md,head,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def rng415(i,k,w,wire,blind=False,extra=0):
 return np.random.default_rng(41513913+i*25173191+(k=='T')*13771+w*178003+wire*127807+blind*4181131+extra)

