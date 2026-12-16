"""Read-only legacy physics. This module alone generates the hidden regime schedules."""
import sys,os,hashlib,json,random
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace as NS
from collections import Counter
from functools import lru_cache
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'state_conditioned_rfl_v462'))
import world as w
import numpy as np
SPLITS={'wire':(1310,4),'grammar':(1320,36),'screen':(1330,28),'select':(1340,40),'cover':(1350,40),'train':(1360,64),'cal':(1370,24),'causal':(1380,24),'stream':(1390,24)}
def roots(s):
    a,n=SPLITS[s];return list(range(a*10**12,a*10**12+n))
def js(x):
    def norm(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v))
    return json.dumps(x,default=norm,allow_nan=False,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def put(n,x):
    with (HERE/n).open('x',encoding='utf8') as f:f.write(js(x))
def rd(n):return json.loads((HERE/n).read_bytes())
def sha(n):return hashlib.sha256((HERE/n).read_bytes()).hexdigest()
def dig(x):return hashlib.sha256(js(x).encode()).hexdigest()
def spec(r,e,t,law,load=0):
    heat,inlet,n,units=w.geometry(r,e)
    g=random.Random(w.seed('463/tape',r,e,t,load));easy=g.random()<.24;jobs=[(0,3,n)]
    for j,(release,amt) in enumerate(zip((2,5,8,10),units)):
        jobs.append((release,min(14,release+(4 if j!=3 else 3)+int(easy)),max(2,amt+g.choice([-1,0,1])+load-int(easy))))
    # High cooling / fragile / intermediate component. No regime names go to the learner.
    sink,fric,short,cut=[(.85,.14,.12,40),(.70,.25,.85,g.choice([6,7,8,9])),(.52,.37,.28,g.choice([9,10,11,12]))][law]
    ds=tuple((g.random()<sink,g.random()<fric,g.random()<short) for _ in range(14))
    return w.Plant(heat,inlet,cut,tuple(jobs),ds)
def schedule(r,kind,n=7,rate=.225):
    g=random.Random(w.seed('463/schedule',r));a=g.randrange(3)
    def other(x):return g.choice([j for j in range(3) if j!=x])
    if kind=='pair':return [a,a,other(a)]
    out=[a]
    for _ in range(n-1):out.append(other(out[-1]) if g.random()<rate else out[-1])
    return out
def roll(r,e,t,z,rule=None,load=0,full=False):return w.rr(spec(r,e,t,z,load),r,rule,full)
def obs(r,e,z,first,full=False):
    # Later arrivals disclose only the first frame. Initial failure search is common to all arms.
    if not first:
        port=w.Port(*w.args(spec(r,e,1040,z),r),when=-1)
        return dict(frame=list(port.public()[0][1:9]),failure=None,admission_jobs=0,admission_steps=0)
    steps=0
    for t in range(96):
        v=roll(r,e,1000+t,z,None,full=full);steps+=len(v['state'])
        if v['bit']!=3:break
    return dict(frame=v['state'][0],failure=v,admission_jobs=t+1,admission_steps=steps)
def context(o):
    f=o['frame'];s=o['failure']
    # Public first frame; first failure adds goal bits + binned mean heat and observed requests.
    return [f[0],f[1],f[3],None if s is None else [s['bit'],int(np.mean([x[0] for x in s['state']])>=6),int(s['request'].count(3)>=2)]]
def symbol(a,b):
    # Signed task result and an independent physical measurement (after first differing action).
    h=next((t for t,(x,y) in enumerate(zip(a['submitted'],b['submitted'])) if x!=y),None)
    delta=None if h is None or h+2>=min(len(a['state']),len(b['state'])) else b['state'][h+2][0]-a['state'][h+2][0]
    d=w.value(b)-w.value(a);z=(int(np.sign(d))+1)*3+(0 if delta is None or delta==0 else 1 if delta<0 else 2)
    return dict(symbol=z,bits=[a['bit'],b['bit']],first_difference=h,heat_difference_at_plus2=delta,hits=[len(a['hits']),len(b['hits'])],steps=[len(a['state']),len(b['state'])])
def oracle(r,e,z):
    s=spec(r,e,0,z);p=w.Port(*w.args(s,r),when=-1);o=[];a=[]
    for _ in range(5):
        x,b=p.public();o.append([*x,b]);a.append(b);p.step()
    xx=dict(ky=np.array([[r,*a[:3]]]),O=np.array([o[:4]]),ab=np.array([[a[3]]]),p0=[0],reach=[True],o4=np.array([o[4]]))
    E=NS(z=xx,sid=0,ct=Counter(),start=lambda h:dict(legal=[True]*4),world=lambda h,t:NS(st=NS(s=NS(native_args=lambda _:w.args(s,r)))),log=lambda *a:None)
    ep=NS(menu=[(a[4],0)]);ep.enact=lambda k:w.Executing(None,ep.menu[k])
    v,_=w.physical.combined(E,0,0,ep,0,[]);b=w.rr(s,r,None,True)
    assert b==w.rr(s,r) and v['bit']==b['bit'] and v['sub']==b['submitted'] and v['tr']==[[[t,*f],rq,ex] for t,(f,rq,ex) in enumerate(zip(b['state'],b['request'],b['executed']))]
    return b

