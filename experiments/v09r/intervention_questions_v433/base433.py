from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.setrecursionlimit(max(3000,sys.getrecursionlimit()));sys.path.insert(0,str(HERE.parent/'retest_process_counterprediction_v432'))
from shared432 import *
from feature430 import all_reads,tracepair,one
from archive429 import splitutility
def world(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=961143300000,blind=962143300000);cfg['seed']=43327183;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i)
 return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def endbit(v):return v[11] if v[2]=='edit' else v[9]
