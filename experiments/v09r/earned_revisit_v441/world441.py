from pathlib import Path
import sys,os
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
W=Path(__file__).resolve().parent;D439=W.parent/'earned_inquiry_v439';sys.path.insert(0,str(D439))
from data439 import e,np,wr,rd,dig,enc,hashlib,json,time,gzip,Counter
from live437 import Path as Live
from plant401 import TapeSource
from types import SimpleNamespace
from dataclasses import replace
from random import Random
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
P0=(.15,.85);SEED=44107119;START=dict(practice=1436144100000,blind=1489144100000);WINDOW=dict(practice=4,blind=6)
PAIRS=list(combinations(range(4),2));NLOCAL=4;NQ=10;NC=6;NZ=5*NC;LIMIT=9;VAL=np.arange(NZ)%5-2;B=128.
def hh(text):return int.from_bytes(hashlib.blake2s(str(text).encode(),digest_size=8).digest(),'little')
def source_law(rt):return hh('order441:'+str(rt))%2
def fullq(a,b):return NLOCAL+PAIRS.index(tuple(sorted([a,b])))
def sg(a,b):return 1 if b>a else -1   # sign of effect of b relative to a in canonical pair
def queryname(q):return 'direct' if q<0 else ('prefix'+str(q) if q<4 else 'whole%d:%d'%PAIRS[q-4])
class Board(e.Quiet):
 def __init__(self,p,*args):
  super().__init__(*args);self.p=p;self.law_cache={}
 def world(self,a,tape):
  if tape<0:return super().world(a,tape)
  key=(a['h'],tape)
  if key in self.law_cache:return self.law_cache[key]
  parent=super().world(a,tape);s=parent.st.s.spec;cut=a['cut'];r=Random(7144169+SEED*521+a['rt']*998003+tape*10037)
  ds=(*s.disturbances[:cut],*((r.random()<self.p,t[1],t[2]) for t in s.disturbances[cut:]))
  spec=replace(s,disturbances=ds);v=SimpleNamespace(st=SimpleNamespace(s=TapeSource(self.W.st.s,a['rt'],spec)));self.law_cache[key]=v;return v
def clear(E):
 E.cache.clear();E.re.clear();E.ro.clear()
 if isinstance(E,Board):E.law_cache.clear()
def cases(i,phase,o,ct):
 c=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'].update(START);S,lib,ip,early,late=e.old.ev.sameC((c,o/'world'),i,None)
 ag={k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:e.old.ev.oldmodel(i,k) for k in 'UT'}
 for w in range(WINDOW[phase]):
  pnl=S.panel(phase,w,84)[0]
  for k in 'UT':
   z=pnl[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];args=(S,c,k,z,ref,phase,w,early[k],late[k],e.Null());orig=e.Quiet(*args);tw=[Board(p,*args) for p in P0];rng=np.random.default_rng(SEED+i*96293+w*491+int(k=='T')*1223+int(phase=='blind')*2473)
   for h in rng.permutation(np.flatnonzero(z['reach']))[:20]:
    h=int(h);r,p=e.old.ordinary(orig,ag[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
    if p is None:continue
    bo,ep=p;a,*others=[tuple(map(int,v)) for v in r['opts']];b=next((v for v in others if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted((a,b));j=e.Case(orig,r,ep,rules);ties=[];cy=[]
    for t in (0,1):
     f,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],f['bit']]);cy.append(j.confirm(t,3))
    ct['two_legal']+=1
    if np.all(e.nn(np.asarray(cy))==0):
     ct['enrolled']+=1
     q=dict(i=i,k=k,w=w,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=e.reduced(bo),x=e.packx(bo,rules,r['g'],ties).tolist())
     yield q,[e.Case(E,r,ep,rules) for E in tw]
    for board in [orig,*tw]:clear(board)
def fproc(ob,did):
 # A generic action-conditional description of changes on every public state channel. No simulator internals or private realized cooling bits.
 n=min(len(did),LIMIT);a=np.asarray(did[4:n-1],int);u=np.asarray(ob[4:n],float);df=np.diff(u[:,1:9],axis=0) if len(u)>1 else np.empty((0,8))
 z=[n/LIMIT,*df.sum(axis=0)/max(1,len(df))]
 for op in range(4):
  b=df[a==op];z.extend([len(b)/max(1,len(df)),*b.sum(axis=0)/max(1,len(b))])
 return np.asarray(z,'f4')
def fromctrl(c):
 return fproc([v[0] for v in c['tr'][:LIMIT]],[v[2] for v in c['tr'][:LIMIT]])
def pairraw(j,t,a,b):
 f,r=j.obs(t,(a,b));return dict(t=t,ref=f,ctrl={a:r[a],b:r[b]})
def effect(bit,ref,g):return int(not(ref&~bit) and bool(bit&~ref&g))-int(bool(ref&~bit))
def measurements(raw,g,a,b):
 # A full comparison includes one public process symbol plus the signed difference; no second update on the very same experience.
 cc={int(k):v for k,v in raw['ctrl'].items()};f=raw['ref'];u=effect(cc[b]['bit'],f['bit'],g)-effect(cc[a]['bit'],f['bit'],g);C=f['steps']+len(cc[a]['sub'])+len(cc[b]['sub']);return fromctrl(cc[b]),int(u),C
def prefix(j,t,a):
 l=Live(j,t,a);l.go(LIMIT);p=l.proof();ob=[l.public[k] for k in range(min(LIMIT,len(l.s.sub)))];return fproc(ob,l.s.did),len(l.s.sub),dict(t=t,path=p)
def compressed(j,t,g):
 rf,c=j.obs(t,range(4));return ([fromctrl(c[a]) for a in range(4)],[effect(c[a]['bit'],rf['bit'],g) for a in range(4)],[len(c[a]['sub']) for a in range(4)],rf['steps'])
def collect(i):
 o=W/'practice';xs=[];roots=[];F=[];V=[];C=[];R=[];ct=Counter();rawf=o/f'proof_{i}.jsonl.gz'
 with gzip.open(rawf,'xt',encoding='utf8',compresslevel=1) as fp:
  for q,tw in cases(i,'practice',o,ct):
   roots.append(q['root']);xs.append(q['x']);oid=source_law(q['root']);fs=[];vs=[];cs=[];refs=[]
   for j in (tw[oid],tw[1-oid]):
    rc=[];fv=[];yv=[];pv=[]
    for t in range(40,72):
     f,v,c,r=compressed(j,t,q['g']);fv.append(f);yv.append(v);pv.append(c);rc.append(r)
     fp.write(enc([q['root'],t,j.raw(t)])+'\n')
    fs.append(fv);vs.append(yv);cs.append(pv);refs.append(rc)
   F.append(fs);V.append(vs);C.append(cs);R.append(refs)
 p=o/f'data_{i}.npz';assert not p.exists();np.savez_compressed(p,root=np.asarray(roots,'i8'),x=np.asarray(xs,'f4'),f=np.asarray(F,'f4'),v=np.asarray(V,'i1'),c=np.asarray(C,'i1'),ref=np.asarray(R,'i1'));s=dict(i=i,n=len(xs),counts=ct,data=dig(p),raw=dig(rawf));wr(o/f'exit_{i}.json',s);return s
if __name__=='__main__':
 o=W/'practice';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),seed=SEED,starts=START,protocol=dig(W/'PROTOCOL.md'),theory=dig(W/'MODEL.md'),collector=dig(Path(__file__)),old_generator=dig(D439/'data439.py')))
 with ProcessPoolExecutor(8) as pool:s=list(pool.map(collect,range(8)))
 wr(o/'done.json',dict(utc=time.time(),shards=s));print(enc([v['n'] for v in s]),flush=True)

