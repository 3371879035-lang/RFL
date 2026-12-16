"""Read-only adapter. Only the harness sees a plant; action functions get public frames."""
import os,sys,json,time,hashlib,pickle,random
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str((D.parent if D.parent.name=='v09r' else D.parent.parent)/'multi_rule_rfl_v463'))
import arena463 as native
W=native.w
def raw(f):
 with open(f,'rb') as h:return pickle.load(h)
def dump(f,x):
 with open(f,'xb') as h:pickle.dump(x,h,protocol=5)
def put(f,obj):
 with open(f,'x',encoding='utf8') as h:json.dump(obj,h,ensure_ascii=False,allow_nan=False,indent=1,default=lambda t:t.tolist())
def read(f):return json.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def seal(f,files):put(f,dict(time=time.time(),files={str(a):sha(a) for a in files}))
def check(f):
 for k,v in read(f)['files'].items():assert sha(k)==v,k
def jobs(fn,seq):
 with ProcessPoolExecutor(int(os.environ.get('RFL_CPU',10))) as pool:
  out=[]
  for i,row in enumerate(pool.map(fn,seq)):
   out.append(row)
   if (i+1)%128==0:print(fn.__name__,i+1,flush=True)
 return out
def step(q,x,a):
 for src,j,lo,hi,dst in reversed(q):
  if a==src and lo<=x[j]<=hi:return dst
 return a
def play(s,q=(),cap=14):
 e=W.v.Session(s,W.v.Identity(),None)
 S=[];R=[];B=[];F=[]
 while e.live and len(R)<cap:
  fr,_=e.inspect();x=list(fr.x[1:9]);a=fr.base
  b=step(q,x,a)
  S.append(x);R.append(a);B.append(b)
  e.override=(len(R)-1,b) if a!=b else None
  e.step();F.append(e.trace[-1].at.action)
 return dict(state=S,request=R,submitted=B,executed=F,hits=[i for i,(a,b) in enumerate(zip(R,B)) if a!=b],bit=None if e.live else int(e.finish().result))
def task(r,e,t,z):return native.spec(r,e,t,z)
def menu(frame):
 heat=frame[0]+2
 return [((a,0,l,h,b),) for a in (1,2,3) for b in range(4) if a!=b and (a,b)!=(2,3) for l,h in [(-100,heat),(heat+1,100)]]
A=((2,0,-100,100,3),)
def wire(r):
 n=0;cases=0
 for z in range(3):
  s=task(r,0,11,z);h=play(s)
  for q in [(),A]+menu(h['state'][0]):
   f=play(s,q);ref=W.rr(s,r,q[0] if q else None,True)
   assert f==ref,(r,z,q)
   n+=len(f['state']);cases+=1
 return dict(root=r,steps=n,cases=cases)
