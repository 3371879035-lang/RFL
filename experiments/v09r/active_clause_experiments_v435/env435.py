"""Physical interventions on the unchanged simulator. Only chronological acquired measurements cross into model435."""
from pathlib import Path
import os,sys,json,gzip,hashlib,time
for k0 in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k0]='1'
HOME=Path(__file__).resolve().parent
sys.setrecursionlimit(4000);sys.path.insert(0,str(HOME.parent/'whole_hypotheses_v414'))
import common414 as old
import numpy as np
from collections import Counter
SEED=43523116;STARTS=dict(practice=1021143500000,blind=1042143500000);EDGES=((0,1),(2,3),(0,2),(1,3));W={'practice':12,'blind':5}
def rd(p):return json.loads(p.read_bytes())
def encode(z):return json.dumps(z,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=lambda t:t.tolist())
def wr(p,z):
 with p.open('x',encoding='utf8') as f:f.write(encode(z))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Null:
 def write(self,s):return len(s)
class Quiet(old.Board):
 # Own receipts below retain both issued actions and full public trajectories; avoid duplicate simulator formatting.
 def log(self,*a):pass
def attach(i,phase,out):
 c=rd(old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'].update(STARTS);world,lib,ip,early,late=old.ev.sameC((c,out/'world'),i,None)
 return c,world,lib,ip,early,late,{k:old.ev.Learner(old.ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:old.ev.oldmodel(i,k) for k in 'UT'}
def terms(bit,ref,g):return np.asarray([int(not(ref&~bit) and bool(bit&~ref&g)),int(bool(ref&~bit))],int)
def code(diff):return 3*(int(diff[0])+1)+int(diff[1])+1
DECODE=np.array([(i//3-1,i%3-1) for i in range(9)],int)
def nn(c):return DECODE[c][...,0]-DECODE[c][...,1]
def first_state(a,b,t):
 n=min(len(a['tr']),len(b['tr']),t+3)
 if n<=t+1:return 3
 return 2 if any(a['tr'][s][0][1:9]!=b['tr'][s][0][1:9] for s in range(t+1,n)) else 1
def edge(a,b,rules,d,rf,g):
 j=d//2;t,src,dst=rules[j];opp=1-j;h,t0=a['sub'],b['sub'];fire=t<len(h) and h[t]==src
 first=next((i for i,(l,r) in enumerate(zip(h,t0)) if l!=r),None)
 if fire:assert first==t and t0[t]==dst and a['tr'][:t]==b['tr'][:t]
 else:assert h==t0 and a['tr']==b['tr'] and a['bit']==b['bit']
 obs=first_state(a,b,t) if fire else 0;od=b['opp'][opp]-a['opp'][opp]
 if j==1:assert od==0
 dy=terms(b['bit'],rf,g)-terms(a['bit'],rf,g)
 return code(dy)*12+3*obs+1+od
def reduced(run):return dict(bit=int(run['bit']),tr=run['tr'],sub=run['sub'])
class Case:
 def __init__(self,E,r,ep,rules):
  self.E=E;self.h=r['h'];self.slot=r['bn'];self.goal=r['g'];self.ep=ep;self.rules=rules;self.cache={};self.refs={}
 def run(self,t,s):
  if (t,s) in self.cache:return self.cache[t,s]
  E=self.E;h=self.h
  if s==0:
   r=reduced(E.play(h,t,self.ep.menu[self.slot]));r['opp']=[int(u<len(r['sub']) and r['sub'][u]==a) for u,a,b in self.rules]
  else:
   stream=self.ep.enact(self.slot);by={v[0]:(j,v[1],v[2]) for j,v in enumerate(self.rules)};op=[0,0]
   def edit(tm,act):
    act=int(act)
    if tm in by:
     j,a,b=by[tm];op[j]=int(a==act)
     if op[j] and s&(1<<j):return b
    return act
   early=edit(4,stream.early);assert E.start(h)['legal'][early]
   ss=old.Session(E.world(E.start(h),t),E.z,h,int(early))
   while ss.e.live:
    tm=len(ss.sub);ob=list(ss.ob());req=stream.next(tm,ob,ss.sub,ss.did,ss.o4[:9]);ss.send(tm,edit(tm,req),ob)
   fin=ss.e.finish();r=dict(bit=int(fin.result),tr=old.pub(fin),sub=list(ss.sub),opp=op);E.ct.update(episodes=1,steps=len(r['tr']),clause_controllers=1)
  self.cache[t,s]=r;return r
 def ref(self,t):
  if t not in self.refs:
   z=self.E.ref(self.h,t);self.refs[t]=dict(bit=int(z['bit']),steps=len(z['tr']))
  return self.refs[t]
 def obs(self,t,masks):
  rr={s:self.run(t,s) for s in sorted(set(masks))};return self.ref(t),rr
 def trial(self,t,d): # paired intervention
  l,h=EDGES[d];rf,rr=self.obs(t,(l,h));return edge(rr[l],rr[h],self.rules,d,rf['bit'],self.goal)
 def confirm(self,t,v):
  rf,rr=self.obs(t,(0,v));return code(terms(rr[v]['bit'],rf['bit'],self.goal)-terms(rr[0]['bit'],rf['bit'],self.goal))
 def factorial(self,t):
  rf,rr=self.obs(t,range(4));z=[edge(rr[l],rr[h],self.rules,d,rf['bit'],self.goal) for d,(l,h) in enumerate(EDGES)];c=[self.confirm(t,v) for v in (1,2,3)]
  assert np.array_equal(DECODE[z[0]//12]+DECODE[z[3]//12],DECODE[c[2]]) and np.array_equal(DECODE[z[2]//12]+DECODE[z[1]//12],DECODE[c[2]])
  return z,c
 def cost(self,t,masks):
  return self.refs[t]['steps']+sum(len(self.cache[t,a]['tr']) for a in masks)
 def raw(self,t):return dict(t=t,ref=self.refs[t],ctrl={m:r for (q,m),r in self.cache.items() if q==t})
def packx(bo,rules,g,ties):
 cx,px=old.encode(bo['tr'],g,rules,[(0,1)]);extra=np.eye(4)[np.asarray(ties)].ravel();return np.r_[cx,px[0],extra].astype('f4')
def cases(i,phase,out,stats):
 c,S,lib,ip,early,late,L,prev=attach(i,phase,out)
 for w in range(W[phase]):
  zs,_,_,_,_=S.panel(phase,w,84)
  for k in 'UT':
   z=zs[k];reference,_=old.ev.V.public_rule(z,lib[k],ip[k]);E=Quiet(S,c,k,z,reference,phase,w,early[k],late[k],Null());rg=np.random.default_rng(SEED+100003*i+173*w+113*(k=='T')+3971*(phase=='blind'))
   for h in rg.permutation(np.flatnonzero(z['reach']))[:24]:
    h=int(h);r,pk=old.ordinary(E,L[k],z,h,prev[k],rg);stats['arrivals']+=1;stats['failures']+=int(r['failed'])
    if pk is None:continue
    bo,ep=pk;opts=[tuple(map(int,v)) for v in r['opts']];u=opts[0];v=next((p for p in opts[1:] if p[0]!=u[0]),None)
    if v is None:continue
    rules=sorted((u,v));case=Case(E,r,ep,rules);ties=[];nets=[]
    for t in (0,1):
     rf,rr=case.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],rf['bit']]);nets.append(int(nn(case.confirm(t,3))))
    stats['two_actions']+=1
    if nets==[0,0]:
     stats['eligible']+=1;yield dict(i=i,k=k,w=w,h=h,root=r['rt'],goal=r['g'],rules=rules,ties=ties,x=packx(bo,rules,r['g'],ties).tolist(),original=reduced(bo)),case
    E.cache.clear();E.re.clear();E.ro.clear()
   stats.update({('physical_'+n):v for n,v in E.ct.items()})

