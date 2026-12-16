from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'discriminating_trials_v409';sys.path.insert(0,str(OLD))
import env409 as ev
from inquiry409 import Bank
import numpy as np, json, gzip, time, hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
def dump(f,x):ev.put(f,x)
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def modes(mode):assert mode in ('wire','formal');return [2] if mode=='wire' else list(range(8))
def world(i,d,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];offset=5000000000 if wire else 0
 c['starts'].update(practice=111141000000+offset,blind=112141000000+offset);c['seed']=410887 if wire else 410173
 W,lib,ip,early,late=ev.sameC((c,d),i,None)
 return c,W,lib,ip,early,late
def rng_for(i,k,ph,w,wire):
 return np.random.default_rng((94101957 if wire else 54101431)+(ph=='blind')*35971273+i*1999337+w*72221+(k=='T')*977)
def previous(i,k):
 a=OLD/'A1'/'models'/str(i)/(k+'.npz');f=OLD/'BC1'/'models'/str(i)/(k+'_teacher.npz')
 with np.load(f,allow_pickle=False) as z:res=z['w']
 return Bank.load(a),res
def query(scene,res):
 diff=scene.v-scene.v[:,scene.direct,None]
 gain=np.einsum('r,rqo,ra->qoa',scene.w,scene.p,diff,optimize=True).max(2).sum(1)
 return int((gain+scene.f@res).argmax())
def begin_out(name):
 p=HERE/name;p.mkdir();(p/'capture').mkdir();(p/'models').mkdir();return p
def traces(folder):
 d={}
 with gzip.open(folder/'native.jsonl.gz','rb') as f:
  for row in f:
   if b',"ordinary","episode",' in row:
    v=json.loads(row);assert v[5]==-1;d[v[0],v[4]]=v[9]
 return d
def array_y(evts):
 return np.asarray([[t['y'][str(a)] for a in range(6)] for t in evts],int)

