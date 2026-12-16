"""The sole online controller. No learner sees simulation state or innovations."""
from features493 import *
import copy
MAXQ=16
K=16
W=168 # action 72, outcome 4, facts 90, paid and block age
BASE=72*2+7
X=BASE+16
def dense(x,w,k):
 return x@w[k+'.weight'].T+w[k+'.bias']
def relu(x):return np.maximum(x,0)
def head(w,m,x):
 a=relu(dense(relu(dense(m,w,'ev.0')),w,'ev.2'))
 b=relu(dense(relu(dense(x,w,'op.0')),w,'op.2'))
 k,v=np.split(dense(a,w,'kv'),2,axis=-1)
 z=(dense(b,w,'query')@k.T)/12
 z[:,m[:,75]==0]=-1e4
 p=np.exp(z-z.max(1,keepdims=True));u=(p/p.sum(1,keepdims=True))@v
 raw=dense(relu(dense(relu(dense(np.concatenate((u,b,u*b),1),w,'mix.0')),w,'mix.2')),w,'mix.4')
 # exact centered representation, probabilities bounded by a single positive radial rescaling
 g=raw[:,11:14].mean(0);mu=prob(g[0])
 d=prob(raw[:,2]);d-=d.mean()
 alpha=min(1.,mu/max(1e-6,-d.min()),(1-mu)/max(1e-6,d.max()))
 p=np.clip(mu+alpha*d,1e-6,1-1e-6);raw[:,2]=np.log(p/(1-p))
 raw[:,9:11]+=g[1:]-raw[:,9:11].mean(0)
 return raw[:,:11]
def prob(a,temp=1.):return 1/(1+np.exp(-np.clip(a/temp,-30,30)))
@functools.lru_cache(5)
def load(name):
 if not name:return None
 with np.load(D/(name+'.npz')) as w:return dict(w)
def event(v,z,q,d,paid):
 b=encode(v,z,q)
 return np.array([*d,*b['summary'],*np.ravel(b['seq']),paid,0],'f')
def history(rows,j):
 m=np.zeros((K,W),'f')
 for k,(e,q,f) in enumerate(rows[-K:]):
  m[k]=f;m[k,-1]=(j-e)/8
 return m
def interaction(z,Q):
 # historical action replay only: no counterfactual world transitions
 if z is None:return np.zeros((len(Q),16),'f')
 x=z['spatial'];n=len(x);e=evtime(z);limit=e if e>=0 else n-1
 danger=z['path'][limit] if e>=0 else z['path'][-1]
 i=np.array(divergence(z,Q));t=i[:,0];active=t>=0
 a=i[:,1]%8;idx=np.where(active,t,n-1);pre=active&(t<limit)
 path=x[:,:2];src=path[idx];step=dirs[a]
 dist0=np.abs(src-danger).max(1)
 vec=step-(x[idx,2:4]-src)
 towards=np.sign((vec*(np.array(danger)-src)).sum(1))
 anchors=np.array([q[7:9] if q[9]>=0 else q[4:6] for q in Q]);valid=anchors[:,0]>=0
 d=np.abs(path[:,None,:]-anchors).max(2)
 hit=(d<=3)&valid
 junction=x[:,5].astype(bool)
 prefix=np.where(active,t,n)
 # no post-divergence path asserted. prefix overlap, anchor footprint & relative exit geometry
 return np.column_stack((np.ones(len(Q)),active,pre,active*(limit-t)/256,prefix/n,
   np.cumsum(junction)[np.maximum(prefix-1,0)]*(prefix>0)/max(1,junction.sum()),
   hit.mean(0),(hit&junction[:,None]).sum(0)/max(1,junction.sum()),
   (np.abs(anchors-danger).max(1)<=3)&valid,
   active*towards,active*dist0/64,active*(x[idx,5]>0),active*(i[:,1]>=8),
   active*(np.minimum(x[idx,22],11)/11),np.full(len(Q),e>=0),np.full(len(Q),not z['y'][2]))).astype('f')
def xq(s,Q,h,i):
 base=np.array([[*s.desc[q],*s.desc[i],h/1536,int(q==i),*s.stats(q),*s.stats(i),float(s.right)] for q in Q],'f')
 return np.column_stack((base,interaction(s.latest,Q)))
def evtime(z):
 k=pressure(z)
 return int(k[0]) if len(k) else -1
class State:
 def __init__(self,c,M,name,ab='full'):
  self.c=c;self.j=c[1];self.M=M.copy();self.name=name;self.ab=ab
  self.i=self.o=incumbent(c);self.desc={self.o:np.zeros(72,'f')};self.group={};self.right=True
  self.latest=None;self.v=None;self.use={};self.left=1536;self.loss=0;self.zones=[];self.ledger=[];self.n=0
 def stats(self,q):
  a,b=self.use.get(q,(0,0));return [min(1,a/6),b/max(1,a)]
 def clone(self):
  s=copy.copy(self)
  for k in ('desc','group','M','use','ledger','zones'):setattr(s,k,getattr(self,k).copy())
  return s
 def menu(self):
  # keep the origin, rollback and incumbent; admit recent new proposals on equal footing
  return list(dict.fromkeys([self.i,self.o,*reversed(self.use),*reversed(self.desc)]))[:MAXQ]
 def forecast(self,Q,h,i=None):
  m=history(self.M,self.j);x=xq(self,Q,h,i or self.i)
  w=load(self.name);r=head(w,m,x)
  if self.ab=='masked':
   a=m.copy();a[:,76:166]=0
   x[:,BASE:]=0; t=head(w,a,x)
   for j,q in enumerate(Q):
    if q not in self.use:r[j]=t[j]
  return r
 def decision(self):
  if not self.n:return self.o,0
  Q=self.menu()
  if not self.name:
   if self.ledger[-1][2] and len(Q)>1:
    q=next((q for q in Q if q not in self.use),Q[1])
    return q,int(self.right and self.left>=512 and seed(*self.c,self.n)%4==0)
   return self.i,0
  if self.left<16 or len(Q)==1:return self.i,0
  r=self.forecast(Q,self.left);p=prob(r[:,2],load(self.name)['temp'])
  val=r[:,9:11].copy()
  val[p<p[0],0]=-np.inf;val[0]=[0,-np.inf]
  if self.left<512 or not self.right:val[:,1]=-np.inf
  j,kind=divmod(int(val.argmax()),2)
  return Q[j],kind
 def take(self,q,kind,t,collect=True):
  # validation buys q and incumbent under the same tape, both fully charged
  i=self.i
  if kind:
   assert self.right and self.left>=512 and q!=i
   self.right=False
  for p in ([q,i] if kind else [q]):
   z=roll(self.c,t,p,cap=self.left,receipt=True)
   self.left-=z['n'];self.n+=1
   if not kind:self.i=p
   if self.v is None:self.v=z
   y=z['y'];fail=int(y is not None and not y[2]);self.loss+=fail
   self.zones.append(hazard(z))
   self.ledger.append([p,z['n'],fail,kind,y,evtime(z),t])
   if y is None:continue
   self.latest=z
   n,w=self.use.get(p,(0,0));self.use[p]=(n+1,w+y[2])
   f=event(self.v,z,p,self.desc[p],kind)
   self.M.append((self.j,p,f))
   if fail and p[9]<0 and self.left>0 and n<2:
    d=candidates(z,p);new={k:g for k,g in d.items() if k not in self.desc}
    choices=select_diverse(new,12,random.Random(seed('cover',self.n,z['n'],tuple(z['path'][-1]))))
    if choices:
     for k,vec in zip(choices,batchdesc(self.v,z,p,choices,new)):
      self.desc[k]=vec;self.group[k]=new[k]
   if collect and p==q:first=z
  if collect:return first if y is not None else None
def continuation(s,q,paid,h,t):
 z=s.clone();z.left=h;z.loss=0
 z.take(q,paid,t,False)
 k=0
 while z.left:
  k+=1;z.take(*z.decision(),t+k,False)
 return z.loss
def labels(c,O,Q,t,event0):
 # identical innovations for ALL programs, never used by the acting policy
 cache={}
 def get(p):
  if p not in cache:cache[p]=roll(c,t,p,receipt=True)
  return cache[p]
 def diff(a,b):return int(any(x!=y for x,y in zip(a['actions'],b['actions'])))
 o=get(O);k=localtime(o,event0);ans=[]
 for q in Q:
  u=get(q);act=diff(o,u);repair=int(localtime(u,event0)<0 and u['n']>=k+8) if act and k>=0 else -1
  factors=[-1]*4
  if q[9]>=0:
   a=get(setedit(O,q[4:7]));b=get(single_b(O,q))
   factors=[int(k>=0 and not a['y'][2] and not o['y'][2] and localtime(a,event0)<0 and a['n']>=k+8 and diff(o,a)),diff(o,b),diff(u,a)*diff(u,b),int(u['y'][2] and not a['y'][2] and not b['y'][2])]
  ans.append([*u['y'],act,repair,*factors])
 return np.array(ans,'f'),sum(v['n'] for v in cache.values())
def point(s,q,paid,t):
 # All candidate identities and pre-read forecasts are fixed before taking action
 Q=s.menu();i=s.i
 free=[j for j,u in enumerate(Q) if u not in s.use and u!=q]
 h=s.left-256
 if len(free)<2 or h<256:return None
 p=dict(block=s.j,Q=Q,free=free,a=q,paid=paid,h=h,pre=history(s.M,s.j),x=xq(s,Q,h,i),ev=hazard(s.v),t=t)
 # target remaining decision budget is fixed independently of receipt length
 if paid:p['x'][:,-1]=0 # only first receipt is considered; never compare paired outcome to a single result
 return p
def snapshot(s,p):
 p['xpost']=p['x'].copy();p['xpost'][:,BASE:]=interaction(s.latest,p['Q'])
 p['post']=history(s.M,s.j);p['ix']=min(len(s.M),K)-1
 p['context']=s.c
 # publicly shared threat: q can alter actions before A's observed hazard on A's recorded path
 z=s.latest;haz=evtime(z)
 p['haz']=haz;p['di']=[x for x,_ in divergence(z,p['Q'])]
 return p
def future(s,p,series,reps):
 Q=p['Q'];c=p['context'];h=p['h'];O=incumbent(c)
 y=[];steps=0
 for a in range(8):
  r,n=labels(c,O,Q,series+a,p['ev']);steps+=n;y.append(r)
 rng=random.Random(seed(c,'support'))
 s=s.clone();s.i=Q[0]
 js=[0,*rng.sample(p['free'],2)]
 # Post-read state, identical incumbent and horizon. Evaluate direct and matched verification decisions.
 losses=[]
 for a in range(reps):
  t=series+100+500*a
  v=[continuation(s,Q[j],0,h,t) for j in js]
  if s.right and h>=512:v.extend(continuation(s,Q[j],1,h,t) for j in js[1:])
  losses.append(v);steps+=len(v)*h
 return dict(y=np.array(y),js=js,losses=losses,steps=steps)

def category(s,p):
 z=s.latest;q=p['a']
 if z['y'][2]:return 'success' if q[6]>=0 else 'base_win'
 if any(w[0]==q and w[4] and w[4][2] for w in s.ledger[:-1]):return 'reversal'
 if q[9]>=0:return 'combo_fail'
 e=p['ev']
 if q[6]>=0 and e and localtime(z,e)<0 and z['n']>=e[0]+8:return 'repair_fail'
 return 'entry_fail' if p['t']==2 else 'other_fail'
def run(r,name,mode,ab='full'):
 M=[];blocks=[];counts=Counter();res={}
 rng=random.Random(seed(r,'reservoir'))
 for j in range(8):
  c=context(r,j,int(j>=4));s=State(c,M,name,ab)
  while s.left:
   t=s.n+1;q,b=s.decision()
   p=point(s,q,b,t) if mode!='ab' and s.n and not b and s.left>=512 else None
   z=s.take(q,b,t)
   if p is not None:
    cat=category(s,p);counts[cat]+=1
    if rng.randrange(counts[cat])==0:
     p['cat']=cat;res[cat]=(s.clone(),p)
  M=s.M
  blocks.append(dict(zones=s.zones,plan=s.i,ledger=s.ledger,loss=s.loss,nmem=len(M)))
 pts=[]
 for ix,cat in enumerate(rng.sample(sorted(res),min(len(res),2 if mode=='train' else 1))):
  s,p=res[cat];snapshot(s,p)
  if mode in ('train','snr'):p.update(future(s,p,10000+ix*10000,8 if mode=='snr' else 2))
  pts.append(p)
 return dict(root=r,name=name,blocks=blocks,pts=pts,eligible=dict(counts))
