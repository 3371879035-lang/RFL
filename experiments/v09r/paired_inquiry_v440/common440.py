from pathlib import Path
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
W=Path(__file__).resolve().parent; OLD=W.parent/'earned_inquiry_v439';sys.path.insert(0,str(OLD))
from policy439 import Library,Plan,WHOLE,NQ,U,E3,describe,np
from memory439 import visible,panel,LOCAL,ar,bucket
from data439 import wr,rd,dig,enc,Counter,gzip,json,time,hashlib
from concurrent.futures import ProcessPoolExecutor
ISSUE_SEED=44006207; BLIND=1367144000000; B=128
def dev(root):return int.from_bytes(hashlib.blake2s(('440dev:'+str(int(root))).encode(),digest_size=4).digest(),'little')%5==0
def raw_rows(path):
 for l in path:
  yield json.loads(l)

