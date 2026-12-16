from pathlib import Path
import sys
P=Path(__file__).resolve().parent;V10=P.parent/'conditional_transfer_v410';V9=P.parent/'discriminating_trials_v409'
sys.path.insert(0,str(V10))
from infra410 import ev,read,dump,sha,traces,array_y,modes,np,Counter,ProcessPoolExecutor,gzip,json,time
from reader410 import Head,sym
from inquiry409 import Bank
from decision411 import Context,Question,Stats,credit,samekeep
def source(i,k):
 a=V9/'A1'/'models'/str(i)/(k+'.npz');th=V9/'BC1'/'models'/str(i)/(k+'_teacher.npz')
 with np.load(a,allow_pickle=False) as z:raw=z['Y'][:,3:,:,1].transpose(0,2,1).astype(float)
 bank=Bank.load(a)
 with np.load(th,allow_pickle=False) as z:r=z['w']
 return bank,r,Head(V10/'fit1'/'models'/str(i)/(k+'_full.npz')),raw,{int(v):j for j,v in enumerate(bank.ids)}
def world(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];extra=5000000000 if wire else 0;c['starts'].update(practice=131141100000+extra,blind=132141100000+extra);c['seed']=4111589 if wire else 4112357
 W,lib,ip,early,late=ev.sameC((c,out/'capture'),i,None);return c,W,lib,ip,early,late
def rng_for(i,k,ph,w,wire):return np.random.default_rng(411713+(770040227 if wire else 0)+i*32452843+(ph=='blind')*12118199+w*76367+(k=='T')*12101)
def prep(name):
 p=P/name;p.mkdir();(p/'models').mkdir();(p/'capture').mkdir();return p

