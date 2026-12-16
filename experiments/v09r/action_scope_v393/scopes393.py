"""Action-centered explanations learned from actual paired experience. No simulator, outcome oracle or root identity in forward()."""
import numpy as np
from copy import deepcopy
from collections import Counter
def concat(rows):return {k:np.concatenate([z[k] for z in rows]) for k in rows[0]}
def sub(z,i):return {k:v[i] for k,v in z.items()}
def takecap(z,n,rng):
 return sub(z,np.sort(rng.choice(len(z['x']),n,replace=False))) if len(z['x'])>n else z
def mixed(old,new,cap,rng):
 if not new:return takecap(old,cap,rng)
 return concat([takecap(old,cap//2,rng),takecap(concat(new),cap//2,rng)])
class Regions:
 def __init__(self,nodes):self.nodes=nodes
 @classmethod
 def zero(cls):return cls([dict(mean=0.,help=0.,harm=0.,n=0,mass=0.)])
 @classmethod
 def fit(cls,X,y,method,mass=6):
  x=np.asarray(X,np.float32);y=np.asarray(y,float);n,d=x.shape
  if n==0:return cls.zero()
  cuts=[];code=np.empty((n,d),np.int32);bin_n=14;changed=np.flatnonzero(y!=0)
  for h in range(d):
   s=x[:,h];u=np.unique(s)
   if len(u)<=12:cs=(u[1:]+u[:-1])*.5
   else:
    # Let successes AND counterexamples put candidate boundaries near rare observed cases, without case weighting the utility target.
    aa=np.quantile(s,np.linspace(.10,.90,7));bb=np.quantile(s[changed],np.linspace(.15,.85,4)) if len(changed) else [];cs=np.unique(np.r_[aa,bb]);cs=cs[(cs>=u[0])&(cs<u[-1])]
   cs=np.asarray(cs,np.float32);cuts.append(cs);code[:,h]=np.searchsorted(cs,s,side='left')+h*bin_n
  nodes=[];leaf=max(9,int(np.ceil(n**(1/3))));depth=max(1,int(np.floor(np.log2(max(2,n/(leaf*3))))));cols=d*bin_n
  def hist(v,ww=None):
   if ww is None:return np.bincount(v,minlength=cols).reshape(d,bin_n).cumsum(1)
   return np.bincount(v,weights=np.repeat(ww,d),minlength=cols).reshape(d,bin_n).cumsum(1)
  def build(ix,mu,hh,ll,lv):
   yy=y[ix];help0=np.maximum(0.,yy);harm=np.maximum(0.,-yy);n0=len(ix);h=help0.sum();l=harm.sum();v=(h-l+mass*mu)/(n0+mass);hp=(h+mass*hh)/(n0+mass);ls=(l+mass*ll)/(n0+mass);at=len(nodes);node=dict(n=n0,mean=float(v),help=float(hp),harm=float(ls),mass=n0);nodes.append(node)
   if lv>=depth or n0<2*leaf or not np.any(yy!=yy[0]):return at
   cc=code[ix].ravel();nl=hist(cc);nr=n0-nl;hl=hist(cc,help0);ll0=hist(cc,harm);hr=h-hl;lr=l-ll0;al=nl+mass;ar=nr+mass
   if method==0:
    sc=(hl*hl+ll0*ll0)/al+(hr*hr+lr*lr)/ar-(h*h+l*l)/(n0+mass)
   else:
    sl=(hl-ll0)/al;sr=(hr-lr)/ar
    sc=np.maximum(sl,0)*nl+np.maximum(sr,0)*nr-max((h-l)/(n0+mass),0)*n0 + .33*nl*nr/n0*abs(sl-sr)
   sc[(nl<leaf)|(nr<leaf)]=-np.inf;field,pos=np.unravel_index(sc.argmax(),sc.shape);gain=sc[field,pos]
   if not np.isfinite(gain) or gain<=1e-10:return at
   b=float(cuts[field][pos]);mask=x[ix,field]<=b;node.update(field=int(field),cut=b,gain=float(gain),left=build(ix[mask],v,hp,ls,lv+1),right=build(ix[~mask],v,hp,ls,lv+1));return at
  build(np.arange(n),0.,0.,0.,0);return cls(nodes)
 def predict(self,x):
  n=len(x);leaf=np.zeros(n,int);stack=[(0,np.arange(n))]
  while stack:
   j,ix=stack.pop();q=self.nodes[j]
   if not len(ix):continue
   if 'field' not in q:leaf[ix]=j
   else:
    a=x[ix,q['field']]<=q['cut'];stack.extend(((q['left'],ix[a]),(q['right'],ix[~a])))
  return leaf
 def route(self,x):
  j=0;out=[]
  while 'field' in self.nodes[j]:
   q=self.nodes[j];b=bool(x[q['field']]>q['cut']);out.append([q['field'],q['cut'],int(b)]);j=q['right' if b else 'left']
  return out
class Program:
 def __init__(self,state=None):
  if state is None:self.T=[[Regions.zero(),Regions.zero()] for _ in range(4)];self.early=Regions.zero()
  else:self.T=[[Regions(q) for q in p] for p in deepcopy(state['late'])];self.early=Regions(deepcopy(state['early']))
 def state(self):return deepcopy(dict(late=[[q.nodes for q in p] for p in self.T],early=self.early.nodes))
 def predict(self,x,base,menu):
  n=len(x);means=np.zeros((n,4,2));gain=means.copy();wt=means.copy();leaf=np.zeros((n,4,2),int)
  for a,trees in enumerate(self.T):
   for h,t in enumerate(trees):
    lf=t.predict(x);leaf[:,a,h]=lf;means[:,a,h]=np.asarray([p.get('cal',p['mean']) for p in t.nodes])[lf];gain[:,a,h]=np.asarray([p['help'] for p in t.nodes])[lf];wt[:,a,h]=1/(.05+np.asarray([p.get('err',.3) for p in t.nodes])[lf])
  pred=(means*wt).sum(2)/wt.sum(2);eligible=~menu;value=np.where(eligible,pred,-np.inf);cmd=value.argmax(1);ii=np.arange(n);use=value[ii,cmd]>0
  heads=[]
  for h in (0,1):
   s=np.where(eligible,means[:,:,h],-np.inf);a=s.argmax(1);heads.append(np.where(s[ii,a]>0,a,base))
  return dict(action=np.where(use,cmd,base),leaf=leaf,pred=pred,means=means,gain=gain,head=np.stack(heads,1))
 def first(self,px,p0):
  j=self.early.predict(px);v=np.asarray([q['mean'] for q in self.early.nodes])[j];return np.where(v>0,1-p0,p0)
class Student(Program):
 def __init__(self,warm,cap,seed):
  super().__init__();self.warm=warm;self.c=cap;self.rng=np.random.default_rng(seed);self.new={k:[] for k in warm};self.service=[];self.gen=0;self.changes=[];self.fit();self.calibrate();self.fit_early()
 def fit(self):
  d=mixed(self.warm['fit'],self.new['fit'],self.c,self.rng)
  for a in range(4):
   ix=(~d['menu'][:,a])&np.isfinite(d['delta'][:,a]);X=d['x'][ix];y=d['delta'][ix,a]
   self.T[a]=[Regions.fit(X,y,h) for h in (0,1)]
  self.gen+=1
 def calibrate(self):
  d=mixed(self.warm['cal'],self.new['cal'],self.c,self.rng)
  for a,ts in enumerate(self.T):
   ix=(~d['menu'][:,a])&np.isfinite(d['delta'][:,a]);x=d['x'][ix];y=d['delta'][ix,a]
   for t in ts:
    lf=t.predict(x);p0=np.asarray([q['mean'] for q in t.nodes]);p=p0[lf];prior=float(np.mean((y-p)**2)) if len(y) else .3
    for j in np.unique(lf):
     m=lf==j;n=m.sum();v=t.nodes[j];v['cal']=float((y[m].sum()+6*p0[j])/(n+6));v['cal_n']=int(n);v['err']=float((((y[m]-p[m])**2).sum()+6*prior)/(n+6))
 def fit_early(self):
  # Each old/new row is a whole 2x4 physically bought slate, never a hindsight-optimal continuation.
  z=mixed(self.warm['early'],self.new['early'],self.c,self.rng);n=len(z['x']);ix=np.arange(n);b=z['base'];a=self.predict(z['xx'].reshape(n*2,-1),b.reshape(-1),z['menu'].reshape(n*2,4))['action'].reshape(-1,2)
  y=z['y'][ix[:,None],np.arange(2)[None,:],a];p=z['p0'];delta=y[ix,1-p]-y[ix,p];self.early=Regions.fit(z['x'],delta,1)
 def ask(self,x,base,menu,fc,seed,mode):
  rng=np.random.default_rng(seed);n=len(x);order=rng.permutation(n)
  if mode=='practice':return [dict(h=int(h),act=-1) for h in order]
  mu=fc['means'];span=abs(mu[:,:,0]-mu[:,:,1]);split=mu[:,:,0]*mu[:,:,1]<0;scope=fc['leaf'];rem=np.zeros_like(span);who=np.full((n,4),-1,np.int64)
  # Completed single-path tasks can call a relevant failure to mind, but NEVER invent the missing paired outcome.
  if self.service:
   ss=self.service[-192:];sx=np.stack([z[0] for z in ss]);failed=np.array([z[1] for z in ss]);surp=np.array([z[2] for z in ss]);roots=np.array([z[3] for z in ss]);prior=float(np.mean(failed*surp))
   for a,trees in enumerate(self.T):
    for h,t in enumerate(trees):
     hist=t.predict(sx)
     for l in np.unique(scope[:,a,h]):
      mem=hist==l;f=mem&failed;yy=scope[:,a,h]==l;ns=int(mem.sum())
      if f.any():
       rem[yy,a]+=(np.sum(surp[f])+3*prior)/(ns+3)*.5;which=np.flatnonzero(f)[np.argmax(surp[f])];who[yy,a]=roots[which]
  impact=fc['gain'].max(2);strategic=(span*(1+split)+impact)*(1+rem);rand=rng.random((n,4));strategic=np.where(menu,-np.inf,strategic);score=strategic+rand*1e-9;best=score.argmax(1);rank=score[np.arange(n),best];left=[int(h) for h in order if not menu[h].all()];res=[]
  while left:
   at=len(res);random_pick=mode=='uniform' or at%4==3
   h=left[0] if random_pick else max(left,key=lambda h:rank[h]);left.remove(h)
   aa=int(rng.choice(np.flatnonzero(~menu[h]))) if random_pick else int(best[h]);res.append(dict(h=h,act=aa,theory=mu[h,aa].tolist(),leaf=scope[h,aa].tolist(),pred=float(fc['pred'][h,aa]),impact=float(impact[h,aa]),recall=float(rem[h,aa]),remembered=int(who[h,aa]),rank=float(strategic[h,aa]),explore=random_pick))
  return res
