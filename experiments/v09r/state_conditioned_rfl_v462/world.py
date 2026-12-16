"""Native dispatch task fixture and public single-step adapter. No physics are reimplemented."""
from pathlib import Path
import sys, json, hashlib, random, inspect
from types import SimpleNamespace as NS
from collections import Counter
from dataclasses import replace
import numpy as np
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/'native_proposals_v460'))
import native460
physical=native460.W.w.physical
Port=physical.Session.__init__.__globals__['B'].p.Port
v=Port.inspect.__globals__['v']
from dispatch import Plant,H
from actor402 import Executing
from functools import lru_cache
SPLITS={'wiring':(1200,4),'train':(1210,64),'trigger_cal':(1220,24),'calibration':(1230,24),'pilot':(1240,24),'check':(1250,24)}
def roots(split):
    start,n=SPLITS[split];return [start*10**12+i for i in range(n)]
def seed(*keys):return int.from_bytes(hashlib.sha256('/'.join(map(str,keys)).encode()).digest()[:8],'big')
def dump(name,x):
    def default(t):
        if isinstance(t,np.ndarray):return t.tolist()
        if isinstance(t,np.generic):return t.item()
        raise TypeError(type(t))
    (HERE/name).write_text(json.dumps(x,ensure_ascii=False,default=default,allow_nan=False,separators=(',',':')),encoding='utf8')
def read(n):return json.loads((HERE/n).read_bytes())
def sha(n):return hashlib.sha256((HERE/n).read_bytes()).hexdigest()
# Hidden law is used only by the generator. Phase suffixes never reach a decision function.
def geometry(root,enc):
    r=random.Random(seed(root,'surface'));heat=r.choice([1,2,3]);intake=r.choice([0,1,2]);n=r.choice([5,6])
    s=random.Random(seed(root,enc,'new jobs'))
    return heat,intake,n,[s.choice([4,5,6]) for _ in range(4)]
@lru_cache(4096)
def world(root,enc,tape,q=0):
    heat,intake,n,units=geometry(root,enc)
    cool=random.Random(seed(root,'law')).random()<.5
    if enc=='B':cool=not cool
    r=random.Random(seed(root,enc,tape,'weather',q))
    # Same exact first frame, independent schedules/noise; no branch-specific public cue.
    # Sensor 7 (next release) is always 2 at entry. Workload probe changes only later jobs.
    easy=r.random()<.24
    jobs=[(0,3,n)]
    for i,(release,amt) in enumerate(zip((2,5,8,10),units)):
        amt=max(2,amt+r.choice([-1,0,1])+(1 if q else 0)-int(easy))
        jobs.append((release,min(H,release+(4 if i!=3 else 3)+int(easy)),amt))
    ds=tuple((r.random()<(.85 if cool else .70),r.random()<(.14 if cool else .25),
              r.random()<(.12 if cool else .85)) for _ in range(H))
    return Plant(heat,intake,40 if cool else r.choice([6,7,8,9]),tuple(jobs),ds)
# Empty legacy programme stack, genuine native passthrough member, no downstream overrides.
plan=NS(layers=());plan.base=plan.core=plan.prior=plan
def args(spec,root):return spec,root,(v.Identity(),),plan,{}
def rr(spec,root,rule=None,full=False):
    # Fast path uses the exact Session/Plant from which Port inherits, not a surrogate.
    # Production pilot uses Port (including downstream Drive and submitted/executed receipt).
    if full:e=Port(*args(spec,root),when=-1,move=None)
    else:e=v.Session(spec,v.Identity(),None)
    hits=[];req=[];sub=[];st=[];did=[]
    while e.live:
        if full:x,r=e.public()
        else:
            fr,_=e.inspect();x,r=fr.x,fr.base
        if rule is None:b=r
        else:
            a,j,lo,hi,d=rule;b=d if r==a and lo<=x[j+1]<=hi else r
        if b!=r:hits.append(len(req))
        req.append(r);sub.append(b);st.append(list(x[1:9]))
        if full:e.when=len(req)-1;e.move=b if b!=r else None
        else:e.override=(len(req)-1,b) if b!=r else None
        e.step();did.append(e.trace[-1].at.action)
    fin=e.finish()
    return dict(state=st,request=req,submitted=sub,executed=did,hits=hits,bit=int(fin.result))
def value(z):return (int(bool(z['bit']&1))+int(bool(z['bit']&2)))/2
def pair(root,enc,t,q,rule,full=False):
    s=world(root,enc,t,q);return rr(s,root,None,full),rr(s,root,rule,full)
def receipt(L,R):
    # End before t+2 is a distinct censored symbol, never an invented terminal reading.
    h=R['hits'];k=h[0] if h else None
    delta=None if k is None or k+2>=len(R['state']) else [y-x for x,y in zip(R['state'][k],R['state'][k+2])]
    m=min(len(L['submitted']),len(R['submitted']));d=sum(a!=b for a,b in zip(L['submitted'],R['submitted']))
    return dict(hits=len(h),window_delta=delta,original=L['bit'],candidate=R['bit'],
        divergence=d,common_frames=m,unmatched_frames=abs(len(L['submitted'])-len(R['submitted'])),
        candidate_frames=len(R['state']),native_steps=len(R['state'])+len(L['state']))
def native_oracle(root):
    # Independently call unmodified physical.combined including its forced four-frame prefix.
    s=world(root,'1',0);e=Port(*args(s,root),when=-1,move=None);obs=[];actions=[]
    for t in range(5):
        x,r=e.public();obs.append([*x,r]);actions.append(r);e.step()
    z=dict(ky=np.array([[root,*actions[:3]]]),O=np.array([obs[:4]]),ab=np.array([[actions[3]]]),p0=[0],reach=[True],o4=np.array([obs[4]]))
    E=NS(z=z,sid=0,ct=Counter(),start=lambda h:dict(legal=[True]*4),world=lambda a,t:NS(st=NS(s=NS(native_args=lambda _:args(s,root)))),log=lambda *a:None)
    ep=NS(menu=[(actions[4],0)]);ep.enact=lambda k:Executing(None,ep.menu[k])
    o,_=physical.combined(E,0,0,ep,0,[]);a=rr(s,root,None,True);b=rr(s,root)
    assert a==b and o['tr']==[[[t,*x],r,y] for t,(x,r,y) in enumerate(zip(a['state'],a['request'],a['executed']))] and o['sub']==a['submitted'] and o['bit']==a['bit']
    return a

