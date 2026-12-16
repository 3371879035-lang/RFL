"""Only public episodes, operation tokens and budget are passed to the model."""
from language533 import *
play=trial
from collections import Counter
import functools,copy
K=16
MAXQ=16
BUD=84
# clause is 19 numbers: 4+8+2+4+1
DOP=38
BASE=2*DOP+7
WIDTH=30
X=BASE+WIDTH
CUT=234
# 38 operation, 4 summary, 14*(8 state + 3 actions + tick mask), 12 event facts, paid and age
WID=38+4+168+12+12+2
def brief(m,x):
 # Only action identity / observed result bits / counts / age, no trajectory or replay.
 m=m.copy();x=x.copy()
 m[...,42:CUT]=0;x[...,BASE:]=0
 return m,x

def dense(x,w,k):
 return x@w[k+'.weight'].T+w[k+'.bias']
def relu(x):return np.maximum(x,0)
def branch(w,m,x,summary_view=False,cache=False):
 a=relu(dense(relu(dense(m,w,'ev.0')),w,'ev.2'))
 b=relu(dense(relu(dense(x,w,'op.0')),w,'op.2'))
 k,v=np.split(dense(a,w,'kv'),2,axis=-1)
 z=(dense(b,w,'query')@k.T)/12
 z[:,m[:,41]==0]=-1e4
 p=np.exp(z-z.max(1,keepdims=True));u=(p/p.sum(1,keepdims=True))@v
 hidden=relu(dense(np.concatenate((u,b,u*b),1),w,'mix.0'))
 z=relu(dense(hidden,w,'mix.2'))
 raw=z[:,:128]@w['mix.4.weight'][:,:128].T+w['mix.4.bias']
 if cache:return hidden,raw
 # No reserved unit, weight or bias participates in upstream scores.
 if 'private' in w and np.any(x[:,82]<0):
  d=z[:,128:]@w['mix.4.weight'][:,128:].T
  j=8*int(summary_view)
  raw[:,3:9]+=d[:,j:j+6]
 # exact centered representation, probabilities bounded by a single positive radial rescaling
 g=raw[:,11:14].mean(0);mu=prob(g[0])
 d=prob(raw[:,2]);d-=d.mean()
 alpha=min(1.,mu/max(1e-6,-d.min()),(1-mu)/max(1e-6,d.max()))
 p=np.clip(mu+alpha*d,1e-6,1-1e-6);raw[:,2]=np.log(p/(1-p))
 raw[:,9:11]+=g[1:]-raw[:,9:11].mean(0)
 return np.c_[raw[:,:11],raw[:,15]],raw[:,14:15]
def head(w,m,x,summary=False):
 # x holds previous and latest replay; the previous view never sees new states.
 last=np.count_nonzero(m[:,41])-1
 if last<=0 or m[last-1,-1]!=m[last,-1]:
  return branch(w,m,x[:,:X])[0]
 mm=m.copy();mm[last,42:CUT]=0
 sx=np.concatenate([x[:,:BASE],x[:,X:]],1)
 s,_=branch(w,mm,sx,True)
 if summary:return s
 f,g=branch(w,m,x[:,:X])
 out=s+prob(g)*(f-s)
 # The ordinal is negative only on the 7 alternating B/AB pairs.
 if np.any(x[:,82]<0):
  ps=prob(s[:,5:7])
  p=ps+prob(f[:,3:5])*(prob(f[:,5:7])-ps)
  p=np.clip(p,1e-7,1-1e-7)
  out[:,5:7]=np.log(p)-np.log1p(-p)
 return out
def prob(a,temp=1.):return 1/(1+np.exp(-np.clip(a/temp,-30,30)))
@functools.lru_cache(5)
def load(name):
 if not name:return None
 with np.load(Path('.')/(name+'.npz')) as w:return dict(w)
scale=np.array([10,3,6,8,4,14,15,4],'f')
eye4=np.eye(4,dtype='f').tolist();eye8=np.eye(8,dtype='f').tolist()+[[0.]*8]
units=[*scale,14.]
@functools.lru_cache(8000)
def code(q):
 result=[]
 for a,j,lo,hi,b in q:
  result.extend([*eye4[a],*eye8[j],max(-1,lo/units[j]),min(1,hi/units[j]),*eye4[b],1])
 return result+[0]*(DOP-len(result))
def replay(q,f):
 return tuple(step(q,s,r) for s,r in zip(observed(f),f['request']))
def edits(f,parent):
 # propose around observed states. keep distinct subsequent programs, stratify by first changed action.
 if len(parent)>=2:return []
 S=np.array(f['state']);med=np.median(S,axis=0).astype(int)
 heat=int(S[0,0])+2
 groups={};seen=set()
 for j,c in [(0,heat),(0,int(med[0])),(3,int(med[3])),(2,int(med[2])),(5,int(med[5])),(4,int(med[4]))]:
  for h,(s,r,b) in enumerate(zip(S,f['request'],f['submitted'])):
   a=( -100,c) if s[j]<=c else (c+1,100)
   for d in range(4):
    if d==b:continue
    q=parent+((r,j,*a,d),)
    if q in seen:continue
    seen.add(q)
    t=next((i for i,(o,v) in enumerate(zip(f['submitted'],replay(q,f))) if o!=v),-1)
    if t>=0:groups.setdefault((t,d),[]).append(q)
 # publicly determined, no seed/law-dependent handle
 rng=random.Random(W.seed('edit',tuple(f['request']),tuple(f['submitted'])))
 groups=list(groups.values());rng.shuffle(groups)
 for g in groups:rng.shuffle(g)
 return [g[i] for i in range(max((len(g) for g in groups),default=0)) for g in groups if i<len(g)]
def dynamics(f):
 s=f['state'];u=f['submitted']
 heat=[];jam=[];short=fr=0;peak=breakheat=0;miss=0
 for x,a,n in zip(s,u,s[1:]):
  h=x[0]+2*a-3
  if h>0:
   heat.append(n[0]-h)
   fr+=int(n[0]>h and a>0 and x[4]>0)
  if x[4] and x[6]>1:
   jam.append(n[5]-x[5]+min(a,x[3]))
   short+=int(a==3 and x[3]>=3 and n[5]>x[5]-3)
  if n[7]&2:peak=max(peak,n[0])
  if (x[7]&2) and not(n[7]&2):breakheat=n[0]
  if (x[7]&1) and not(n[7]&1):miss=n[5]
 return [sum(heat)/(len(heat)+1),fr/5,short/4,sum(jam)/(len(jam)+1),peak/10,breakheat/10,miss/10,
         sum(not(x[7]&2) for x in s)/14,sum(not(x[7]&1) for x in s)/14,
         max(x[0] for x in s)/10,sum(int(x[4]>0 and x[2]<=1) for x in s)/14,sum(a==3 for a in u)/14]
def token(q,f,paid):
 y=f['bit'];n=len(f['state']);s=np.array(f['state'],'f')/scale
 u=np.zeros((14,12),'f');u[:n,:8]=s
 u[:n,8:11]=np.array([f['request'],f['submitted'],f['executed']]).T/3;u[:n,11]=1
 counts=np.bincount(f['request'],minlength=4)/14
 return np.array([*code(q),y&1,y>>1,len(f['hits'])/14,n/14,*u.ravel(),*s.mean(0),*counts,*dynamics(f),paid,0],'f')
def history(M,j,hidden=False):
 m=np.zeros((K,WID),'f')
 for k,(e,u) in enumerate(M[-K:]):
  m[k]=u;m[k,-1]=(j-e)/8
 if hidden:m[:,42:CUT]=0
 return m
def rel(Q,f):
 u=f['submitted'];a=f['request'];s=f['state'];n=len(a);out=[]
 for q in Q:
  b=replay(q,f)
  diff=[i for i in range(n) if b[i]!=u[i]]
  new=[i for i in diff if b[i]!=a[i]];cancel=[i for i in diff if b[i]==a[i]]
  kept=sum(u[i]==b[i]!=a[i] for i in range(n))
  t=diff[0] if diff else n-1
  take=[i for i in range(n) if b[i]!=a[i]]
  key=take or diff
  zz=max(1,len(key))
  h=[s[i][0] for i in key]
  changes=[b[i]-u[i] for i in key]
  timely=[s[i][2] for i in key]
  proc=[len(take)/14,max(h,default=0)/10,sum(h)/(10*zz),sum(s[i][5] for i in key)/(14*zz),
   sum(y<=1 for y in timely)/zz,sum(max(0,g) for g in changes)/(3*zz),
   sum(max(0,-g) for g in changes)/(3*zz),sum(s[i][7]==3 for i in key)/zz,
   sum(int(b[i]==3 and s[i][3]>=3) for i in key)/zz,
   sum((b[i]-u[i])*s[i][0] for i in key)/(30*zz),
   sum((b[i]-u[i])*(s[i][2]<=1) for i in key)/(3*zz),
   sum((s[i+1][0]-s[i][0]-2*u[i]+3) for i in key if i<n-1)/zz]
  out.append([*proc,len(diff)/14,len(new)/14,len(cancel)/14,kept/14,t/14,*eye4[b[t]],*eye4[u[t]],s[t][0]/10,s[t][2]/6,s[t][3]/8,sum(x-y for x,y in zip(b,u))/42,int(bool(diff))])
 return np.array(out,'f')
@functools.lru_cache(None)
def table():return read('coverage.json')['table']
def retrieve(s,pool):
 from coverage533 import greedy
 scores=s.estimate(pool,s.left)[:,11]
 return greedy(scores,s.last,pool,table())
def complement(Q,v):
 z=rel(Q,v)
 for i in range(2,len(Q)):
  d=np.subtract(replay(Q[i],v),v['submitted'])
  orient={1:-1,2:1}.get(v['bit'])
  z[i,11]=(np.maximum(0,orient*d) if orient else np.abs(d)).sum()/42
 return z
def partial_edits(q,v):
 dest,fields={1:(1,(0,4,8)),2:(3,(2,5,8))}[v['bit']]
 out=[]
 for t,(x,r,b) in enumerate(zip(v['state'],v['request'],v['submitted'])):
  if b==dest:continue
  for j in fields:
   l=(*x,t)[j];band=(-100,l) if j in (2,8) else (l,100)
   for base in ([q] if len(q)<2 else [q[:1],q[1:]]):
    out.append(base+((r,j,*band,dest),))
 return list(dict.fromkeys(out))[:5]
ENABLED=not Path('replica.json').exists()
class State:
 def __init__(self,j,M,name,ab='full'):
  self.M=M.copy();self.j=j;self.name=name;self.ab=ab;self.plan=();self.right=True
  self.left=BUD;self.use={};self.log=[];self.pool=[];self.last=None;self.loss=0
 def clone(self):
  s=copy.copy(self)
  for key in ('M','pool','use','log'):setattr(s,key,getattr(self,key).copy())
  return s
 def base_menu(self):
  if self.log and self.name and self.chain_ready() and self.left>=5 and len(self.pool)==14:return [self.plan,(),*self.pool]
  options=list(dict.fromkeys([self.plan,(),*reversed(self.use),*self.pool]))
  return [u for u in options if self.ab!='single' or len(u)<2][:MAXQ]

 def menu(self):
  Q=self.base_menu()
  if not self.log or self.left<5 or self.last['bit'] not in (1,2) or len(self.plan)==1 or self.chain_ready():return Q
  new=[q for q in partial_edits(self.plan,self.last) if q not in Q and q not in self.use and (self.ab!='single' or len(q)<2)]
  slots=[j for j,q in enumerate(Q) if j and q and q not in self.use]
  n=min(len(slots),len(new))
  if n:
   for j,q in zip(slots[-n:],new[:n]):Q[j]=q
  return Q
 def stats(self,q):
  n,s=self.use.get(q,(0,0));return n/6,s/max(1,n)
 def query(self,Q,h):
  x=np.array([[*code(q),*code(self.plan),h/BUD,q==self.plan,*self.stats(q),*self.stats(self.plan),float(self.last['bit']==3)] for q in Q],'f')
  past=rel(Q,self.log[-2][1]) if len(self.log)>1 else np.zeros((len(Q),WIDTH),'f')
  if len(Q)==16 and Q[:2]==[self.plan,()] and len(self.plan)==1 and all(Q[i+1]==self.plan+Q[i] for i in range(2,16,2)):
   # shared menu ordinal. Pair-axis replay probes only in Full.
   x[2:,82]=-np.repeat(np.arange(7,0,-1)/7,2)
   return np.c_[x,complement(Q,self.last),past]
  return np.c_[x,rel(Q,self.last),past]
 def estimate(self,Q,h):
  w=load(self.name);x=self.query(Q,h);m=history(self.M,self.j)
  if self.name.startswith(("d","base_d")):m,x=brief(m,x)
  out=head(w,m,x)
  if self.ab=='masked':
   m[:,42:CUT]=0;x[:,BASE:]=0;alt=head(w,m,x)
   for k,q in enumerate(Q):
    if q not in self.use:out[k]=alt[k]
  return out
 def choose(self):
  if not self.log:return (),False
  Q=self.menu()
  if len(Q)<2 or self.left<5:return self.plan,False
  if not self.name:
   if self.last['bit']!=3:return next((q for q in Q if q not in self.use),Q[1]),False
   return self.plan,False
  if self.chain_ready():
   out=self.estimate(Q,self.left)
   if self.name in ('r','s','r2','s2','d','d2'):
    from switch533 import decide
    return Q[decide(self.name[0],out,Q,self.last['bit'],False)['pick']],False
   return Q[int(out[:,2].argmax())],False
  p=self.estimate(Q,self.left);v=p[:,9].copy()
  v[0]=0;v[p[:,2]<p[0,2]]=-np.inf
  return Q[int(v.argmax())],False
 def chain_ready(self):
  return self.ab!='single' and len(self.log)>=2 and len(self.plan)==1 and (ENABLED or self.last['bit'] in (1,2)) and self.log[-2][0]==() and self.log[-2][1]['bit']==0 and (ENABLED or self.last['executed']!=self.log[-2][1]['executed']) and not self.log[-1][2]
 def observe(self,q,v,paid):
  n=len(v['request']);self.left-=n;assert self.left>=0
  self.log.append((q,v,paid));self.loss+=int(v['bit'] is not None and v['bit']!=3)
  if not paid:self.plan=q
  if v['bit'] is None:return
  cnt,wins=self.use.get(q,(0,0));self.use[q]=cnt+1,wins+int(v['bit']==3)
  self.M.append((self.j,token(q,v,paid)));self.last=v
  if self.name and self.left>=5 and self.chain_ready():
   pool=[q+(b,) for b in active(v)]
   ix=retrieve(self,pool)
   self.pool=[u for i in ix for u in (pool[i][1:],pool[i])]
   return
  if self.left>=5 and len(q)<2 and (not self.pool or v['bit']!=3) and cnt<2:
   entries=edits(v,q)[:12]
   if len(q)==1 and v['bit'] in (1,2):
    # add time/deadline/queue or heat interventions to normal online practice
    add=[]
    for t,(x,r,b) in enumerate(zip(v['state'],v['request'],v['submitted'])):
     d=3 if v['bit']==2 else 1
     if d!=b:
      for j in ((2,5,8) if d==3 else (0,4,8)):
       level=(*x,t)[j]
       band=(-100,level) if j in (2,8) else (level,100)
       add.append(q+((r,j,*band,d),))
    entries=list(dict.fromkeys(add))[:5]+entries
   self.pool=list(dict.fromkeys(entries[:12]+self.pool))[:32]
def act(c,s,q,paid,t):
 sp=task(*c[:2],t,c[2])
 if paid:
  assert s.right and s.left>=28 and q!=s.plan
  s.right=False
 for a in ([q,s.plan] if paid else [q]):s.observe(a,play(sp,a,s.left),paid)
def continuation(c,s,q,paid,t,h):
 z=s.clone();z.left=h;z.loss=0
 act(c,z,q,paid,t)
 while z.left:
  t+=1;act(c,z,*z.choose(),t)
 return z.loss
def labels(c,Q,t):
 sp=task(*c[:2],t,c[2]);cache={}
 def get(q):
  if q not in cache:cache[q]=play(sp,q)
  return cache[q]
 def diff(z,v):return any(a!=b for a,b in zip(z['executed'],v['executed']))
 o=get(());out=[]
 for q in Q:
  v=get(q);y=v['bit']
  f=[-1]*4
  if len(q)==2:
   a=get(q[:1]);b=get(q[1:])
   f=[int(bool(a['bit']&~o['bit']) and a['bit']!=3),int(diff(b,o)),int(diff(v,a) and diff(v,b)),int(y==3 and a['bit']!=3 and b['bit']!=3)]
  out.append([y&1,y>>1,int(y==3),int(diff(v,o)),int(bool(y&~o['bit'])) if o['bit']!=3 else -1,*f])
 return np.array(out,'f'),sum(len(v['state']) for v in cache.values())
def supervise(c,s,p,offset):
 Q=p['Q'];h=p['h'];z=s.clone();z.plan=Q[0]
 rng=random.Random(W.seed(c[:2],offset,'compare'))
 js=[0,*rng.sample(p['free'],2)];ys=[];loss=[];steps=0
 for k in range(8):
  a,n=labels(c,Q,offset+k);ys.append(a);steps+=n
 for k in range(2):
  t=offset+100+k*200
  u=[continuation(c,z,Q[b],False,t,h) for b in js]

  steps+=h*len(u);loss.append(u)
 p.update(y=np.array(ys),js=js,losses=loss,steps=steps)
def paid_value(c,s,key):
 Q=s.menu();h=s.left
 rng=random.Random(W.seed(c[:2],'paid',key))
 if s.name:
  w=s.estimate(Q,h)
  v=w[:,9].copy();v[w[:,2]<w[0,2]]=-np.inf;v[0]=0
  best=int(v.argmax());top=1+int(w[1:,10].argmax())
 else:
  best=Q.index(s.choose()[0]);top=rng.randrange(1,len(Q))
 challenger=[top]
 if len(Q)>2:challenger.append(rng.choice([j for j in range(1,len(Q)) if j!=top]))
 def rollout(j,b,t):
  a=s.clone();a.loss=0
  act(c,a,Q[j],b,t);a.right=False
  while a.left:
   t+=1;act(c,a,*a.choose(),t)
  return a.loss
 result=[]
 for k in range(3):
  t=10000+key*1000+k*200
  result.append([rollout(best,False,t)]+[rollout(j,True,t) for j in challenger])
 return dict(m=history(s.M,s.j),x=s.query(Q,h),q=Q,best=best,idx=challenger,y=result,h=h,steps=3*h*(1+len(challenger)))
def train_rate(r):return (.10,.225,.40,.55)[(r//2)%4]
def simulate(row):
 r,name,train,ab=row
 seq=native.schedule(r,'flow',8,train_rate(r) if train else (.225 if r%2==0 else .4))
 M=[];bids=[];saves=[];blocks=[];rng=random.Random(W.seed('sampling',r))
 for j,z in enumerate(seq):
  c=r,j,z;s=State(j,M,name,ab);t=0;points={};offers=[]
  while s.left:
   q,pay=s.choose();t+=1;p=None
   if train and s.log and s.right and s.left>=28 and len(s.menu())>1:offers.append(s.clone())
   if train and s.log and s.left>=28 and not pay and not s.chain_ready():
    Q=s.menu();free=[k for k,u in enumerate(Q) if u not in s.use and u!=q]
    if len(free)>=2:
     h=s.left-14;p=dict(pre=history(s.M,j),x=s.query(Q,h),h=h,free=free,Q=Q,a=q,j=j,t=t)
   act(c,s,q,pay,t)
   if p:
    cat='entry' if len(s.log)==2 else ('combo' if len(q)==2 else ('win' if s.last['bit']==3 else 'fail'))
    p.update(cat=cat,post=history(s.M,j),xpost=np.c_[p['x'][:,:BASE],rel(Q,s.last),p['x'][:,BASE:X]])
    points.setdefault(cat,[]).append((c,s.clone(),p))
  M=s.M;blocks.append(dict(plan=s.plan,log=s.log,loss=s.loss,nmem=len(M)))
  if offers:bids.append((c,rng.choice(offers)))
  if points:saves.append(rng.choice([rng.choice(g) for g in points.values()]))
 pts=[]
 for k,(c,s,p) in enumerate(rng.sample(saves,min(len(saves),4))):
  supervise(c,s,p,1000+1000*k);pts.append(p)
 return dict(r=r,name=name,ab=ab,blocks=blocks,pts=pts,paid=[paid_value(c,s,i) for i,(c,s) in enumerate(rng.sample(bids,min(len(bids),4)))])
