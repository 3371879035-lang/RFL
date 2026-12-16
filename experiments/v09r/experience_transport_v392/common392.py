from pathlib import Path
import os,sys,json,gzip,hashlib
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
import numpy as np
E=Path(__file__).resolve().parent; OLD=E.parent/'counterfactual_reaction_v391';sys.path.insert(0,str(OLD))
from program391 import Program,PRE_NAMES,LIVE_NAMES,Tree
from collections import Counter,defaultdict
K=('U','T'); ARMS=('ask','paired','ordinary'); EX=('own','reuse','average_gap','scope','paired_net','natural_net')
NAMES=tuple(PRE_NAMES)+tuple(LIVE_NAMES)+tuple('incoming_'+str(i) for i in range(4))
def js(p):return json.loads(p.read_bytes())
def put(p,o):
 with p.open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def npz(p,**a):
 with p.open('xb') as f:np.savez_compressed(f,**a)
def arr(p):
 with np.load(p) as t:return {k:t[k] for k in t.files}
def hashcode(ids,s):
 x=np.asarray(ids,dtype=np.uint64)^np.uint64(s);x=(x^(x>>16))*np.uint64(0x45d9f3b)&np.uint64(0xffffffff);x=(x^(x>>16))*np.uint64(0x45d9f3b)&np.uint64(0xffffffff);return x^(x>>16)
def yscore(b,z,g):
 b,z,g=np.broadcast_arrays(b,z,g);return np.where((b&~z)!=0,-1,((z&~b&g)!=0).astype(int))
def cent(y):return y-y.mean(-1,keepdims=True)
def orient(ids,pre,raw,ret,ad,source):
 role=(hashcode(ids,3925573+source*217)%2).astype(int);ru=raw.start(pre[:,0])[0];mu=np.zeros(len(pre),int) if ad=='reference' else (raw if ad=='raw_live' else ret).start(pre[:,0])[0];return role,np.where(role,ru,mu)
def extract(pre,obs,reach,nom,role,u,raw,ret,ad):
 n=len(pre);ix=np.arange(n);xp=pre[ix,u];xo=obs[ix,u];ar=reach[ix,u];nm=nom[ix,u];v=raw.respond(xp,xo,ar,nm)[0];w=np.full(n,-1,int) if ad=='reference' else v if ad=='raw_live' else ret.respond(xp,xo,ar,nm)[0];q=np.where(role,v,w);orig=np.where(ar,np.where(q<0,nm,q),-1);return np.c_[xp,xo,(orig[:,None]==np.arange(4)).astype(float)].astype(np.float32),orig
def models(i,k):
 q=OLD/'run1'/str(i);f=js(q/'frozen.json')[k];return Program.load(f['current_live']),Program.load(f['retained_live']),js(q/'adopt.json')[k]
def archive_src(i):
 d=OLD/'run1'/str(i);end=js(OLD/'run1/train_end.json')['waves'];c=js(OLD/'run1/start.json')['cfg'];data={k:defaultdict(list) for k in K};md={k:models(i,k) for k in K}
 for j in range(end):
  if j%c['cycle']>=c['cycle']-c['validation_waves']:continue
  b=d/f'{j:03}_practice'
  with np.load(b/'before_first.npz') as F,np.load(b/'before_terminal.npz') as O,np.load(b/'terminal_bits.npz') as T:
   for k in K:
    t=k+'_';sel=O[t+'sel'];pre=F[t+'pre'][sel];ids=F[t+'ids'][sel];g=F[t+'g'][sel];reach=O[t+'arr'][sel];nm=O[t+'nom'][sel];obs=O[t+'obs'][sel];bits=T[t+'bits'];B=bits[:,0,0];role,u=orient(ids,pre,*md[k],i);x,orig=extract(pre,obs,reach,nm,role,u,*md[k]);ix=np.arange(len(ids));N=bits[ix,u,1:];D=bits[ix,1-u,1:];sn=yscore(B[:,None],N,g[:,None]);sf=yscore(B[:,None],D,g[:,None])
    for name,v in dict(ids=ids,role=role,g=g,u=u,x=x,orig=orig,sn=sn,sf=sf,ok=reach[ix,u],paired=reach[ix,1-u],B=B,bn=N,bf=D).items():data[k][name].append(v)
 o=E/'archive'/f'{i}.npz';all0={k+'_'+s:np.concatenate(li) for k,z in data.items() for s,li in z.items()};npz(o,**all0);return {k:int(len(set(map(int,all0[k+'_ids'])))) for k in K}
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 d=E/'archive';d.mkdir()
 with ProcessPoolExecutor(max_workers=6) as ex:out=list(ex.map(archive_src,range(8)))
 put(d/'index.json',dict(roots=out,only='V391 discover',files={str(i):hashlib.sha256((d/f'{i}.npz').read_bytes()).hexdigest() for i in range(8)}))
