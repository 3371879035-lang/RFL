"""Old system provides identical native situations and the fixed comparator only. New agent sees public physical inputs."""
from pathlib import Path
import sys,os,time,gzip,json,hashlib,itertools
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'learning_to_inquire_v458'))
import arena458 as legacy
from credit458 import torch,np,nn,p,w,W
BUD=504;END=924;SEEDS=(46011,46023,46041);MODES=('paired','symmetric')
BASE={'sh460_train':910*10**12,'sh460_field':950*10**12,'wire460_train':990*10**12,'wire460_field':1030*10**12}
W.BASES.update(BASE)
OH=np.eye(4,dtype='f4');HD=114;AD=33;PD=30;NZ=30
def stamp(out,phase,**kw):
    from datetime import datetime
    tmp=out/'status.tmp';tmp.write_text(json.dumps(dict(phase=phase,local=datetime.now().astimezone().isoformat(timespec='seconds'),**kw)),encoding='utf8');tmp.replace(out/'status.json')
def compact(x):
    tr=x['tr'];sub=x['sub'];n=len(tr);ss=np.tanh(np.array([r[0][1:9] for r in tr],dtype='f4')/4.);dv=np.array(sub)!=np.array([r[2] for r in tr])
    return np.array([v for h in (3,7,14) for v in (min(n,h)/h,*ss[min(h,n)-1],dv[:h].mean())],'f4')
def pc(a,b):
    if len(a['sub'])!=len(b['sub']):return 4+int(len(b['sub'])>len(a['sub']))
    if any(x[0][1:9]!=y[0][1:9] for x,y in zip(a['tr'],b['tr'])):return 3
    if any(x[2]!=y[2] for x,y in zip(a['tr'],b['tr'])):return 2
    return int(a['sub']!=b['sub'])
class Space:
    def __init__(self,ar,orig,history,current):
        self.ar=ar;self.g=int(ar.c.s['g']);self.legal=np.array(ar.c.s['early_legal'],bool)
        self.carry={int(t):(int(a),int(b)) for t,a,b in ar.E.carry};self.history=history;self.current=current
        cf=[v for t,(a,b) in sorted(self.carry.items()) for v in (t/14.,*OH[a],*OH[b])]
        self.h=np.r_[compact(orig),compact(history),compact(current),int(bool(self.g&1)),int(bool(self.g&2)),self.legal,cf].astype('f4');assert len(self.h)==HD
        # Production grammar comes only from public requests and incumbent. Never consult the legacy catalogue when constructing it.
        slots={(int(t),int(a)) for x in (orig,history,current) for t,a in enumerate(x['sub']) if t>=4 and t not in self.carry}
        slots.update((t,a) for t,(a,b) in self.carry.items());ats=[]
        for t,a in sorted(slots):
            was=self.carry[t][1] if t in self.carry else a
            for b in range(4):
                if b!=was and (t!=4 or self.legal[b]):ats.append((t,a,b))
        self.ats=ats;self.atvec={}
        for t,a,b in ats:
            was=self.carry[t][1] if t in self.carry else a
            def state(x):return np.tanh(np.array(x['tr'][t][0][1:9],dtype='f4')/4) if t<len(x['sub']) else np.zeros(8,'f4')
            self.atvec[t,a,b]=np.r_[1,t/14.,t in self.carry,OH[a],OH[was],OH[b],t<len(current['sub']),t<len(current['sub']) and current['sub'][t]==was,state(current),state(history)].astype('f4')
        self.pgs=[(a,) for a in ats]+[(a,b) for a,b in itertools.combinations(ats,2) if a[0]!=b[0]];self.pgset=set(self.pgs)
        self.x=np.stack([self.features(a) for a in self.pgs]);self.cache={};self.refs={}
        self.fixed=[self.rel(ar.E.ps[k]) for k in ar.c.ids]
        assert len(set(self.fixed))==3 and all(t in self.pgset for t in self.fixed)
    def rel(self,rules):
        s={int(t):(int(a),int(b)) for t,a,b in rules};out=[]
        for t in sorted(set(s)|set(self.carry)):
            a=(s[t] if t in s else self.carry[t])[0];was=self.carry.get(t,(a,a))[1];dst=s.get(t,(a,a))[1]
            if dst!=was:out.append((t,a,dst))
        return tuple(out)
    def features(self,pg):
        x=np.zeros((2,AD),'f4')
        for j,k in enumerate(pg):x[j]=self.atvec[k]
        return x.ravel()
    def actual(self,t,pg):
        key=(t,pg)
        if key not in self.cache:
            rules=dict(self.carry)
            for tm,a,b in pg:rules[tm]=(a,b)
            E=self.ar.E.j
            z,_=W.w.physical.combined(E.E,E.h,t,E.ep,E.slot,[(tm,*v) for tm,v in sorted(rules.items())])
            self.cache[key]=dict(bit=int(z['bit']),tr=z['tr'],sub=list(z['sub']))
        return self.cache[key]
    def ref(self,t):
        if t not in self.refs:self.refs[t]=self.ar.E.j.ref(t)
        return self.refs[t]
    def effect(self,t,pg):return int(p.old.effect(self.actual(t,pg)['bit'],self.ref(t)['bit'],self.g))
    def pair(self,t,l,r):
        a,b=self.actual(t,l),self.actual(t,r);rf=self.ref(t)
        assert np.array_equal(a['tr'][0][0],b['tr'][0][0])
        dy=self.effect(t,r)-self.effect(t,l);fee=int(rf['steps']+len(a['sub'])+(len(b['sub']) if l!=r else 0));assert fee<=42
        return 5*pc(a,b)+dy+2,fee
    def verify(self,t,l,r):
        if l==r:return np.zeros(4,'i1'),0
        out=[self.pair(t+j,l,r) for j in range(4)]
        return np.array([z%5-2 for z,f in out],dtype='i1'),sum(f for z,f in out)
def spaces(a0,A,B):
    # 100 was paid in inherited admission; 101 and 109 are the same paid prefix as V459. Shallow policy never sees legacy embeddings.
    sa,fa=a0.pair(101,w.Q[0]);sb,fb=B.pair(101,w.Q[0]);now=A.native(109,0)
    def make(old,ar,current):return Space(ar,ar.c.s['original'],old.native(100,0),current)
    prefix=int(A.c.spent+B.c.spent+fa+fb+len(now['sub']))
    return make(a0,A,now),make(B,B,B.native(101,0)),prefix
def old_equivalence(sp,t):
    for j,pg in enumerate([(),*sp.fixed]):
        a,b=sp.actual(t,pg),sp.ar.native(t,j)
        assert p.enc(a['tr'])==p.enc(b['tr']) and list(a['sub'])==list(b['sub']) and a['bit']==b['bit'],(sp.ar.c.root,j,t)
