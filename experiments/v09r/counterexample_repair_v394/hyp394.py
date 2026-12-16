"""Witness induction, online revision and executable early/late rules. No task simulator or terminal in decisions."""
import numpy as np,copy
from collections import Counter
def inside(G,X):
 n=len(X);m=np.ones(n,bool)
 for j,c,side in G:m&=(X[:,j]>c) if side else (X[:,j]<=c)
 return m
def match(G,x):return all((x[j]>c)==bool(s) for j,c,s in G)
def learn_guard(X,y,seed):
 """Choose a signed, empirically productive subgroup from complete tried differences. A root/ancestor is also a candidate."""
 y=np.asarray(y,float);n=len(y)
 if not n or not np.any(y>0):return None
 leaf=max(3,int(np.ceil(n**(1/3))));ix=np.arange(n);gate=[];mass=y.sum();value=float(mass/np.sqrt(n+4));X=np.asarray(X,np.float32)
 while len(ix)>=2*leaf:
  xx=X[ix];yy=y[ix];nr=len(ix);order=np.argsort(xx,axis=0,kind='stable');ss=np.take_along_axis(xx,order,axis=0);cnt=np.arange(1,nr)[:,None];ls=yy[order].cumsum(0)[:-1];ok=(ss[:-1]<ss[1:])&(cnt>=leaf)&(nr-cnt>=leaf)
  l=np.where(ok,ls/np.sqrt(cnt+4),-np.inf);r=np.where(ok,(yy.sum()-ls)/np.sqrt(nr-cnt+4),-np.inf);sc=np.maximum(l,r);at,fe=np.unravel_index(sc.argmax(),sc.shape);val=float(sc[at,fe])
  if val<=value+1e-9:break
  cut=float((float(ss[at,fe])+float(ss[at+1,fe]))*.5);side=bool(r[at,fe]>l[at,fe]);ms=(xx[:,fe]>cut) if side else (xx[:,fe]<=cut);ix=ix[ms];gate.append([int(fe),cut,int(side)]);value=val
 return (gate,dict(n=n,support=int(len(ix)),gain=float(y[ix].sum()),index=value)) if value>0 else None
def apply(rules,x,base,legal):
 for r in rules:
  u=r['u']
  if (u<0 or legal[u]) and match(r['gate'],x) and match(r['extra'],x):
   return (base if u<0 else u),r
 return base,None
def later(rule,z,nom):
 return int(rule['v']) if rule is not None and rule['v']>=0 and match(rule['after'],z) else int(nom)
def estimate(row,rules):
 u,r=apply(rules,row['x'],row['base'],row['legal'])
 if u==row['base']:i=0
 elif u==row['u']:i=1
 else:return None
 nom=row['nom'][i]
 if nom<0:a=-1
 else:a=later(r,row['z'][i],nom)
 if a==nom:j=0
 elif a==row['v']:j=1
 else:return None
 return row['Y'][i*2+j]
class Learner:
 def __init__(self,seed,cap):self.seed=seed;self.cap=cap;self.rows=[];self.ret=[];self.draft=None;self.refine=None;self.generation=0;self.arch=[];self.ls=np.zeros(4);self.mass=0;self.last=None
 def state(self):return dict(ret=self.ret,draft=self.draft,refine=self.refine,gen=self.generation,weights=self.weights().tolist(),last=self.last)
 def weights(self):
  v=self.ls/max(1,self.mass)**.5;w=np.exp(v-v.max());return w/w.sum()
 def observe(self,row):
  self.rows.append(row)
  for pr,bit in zip(row['p4'],row['bits'][::2]):
   self.ls=self.ls*.998+np.log(np.maximum(.000001,pr[:,bit]));self.mass=self.mass*.998+1
 def question(self,x,sg,base,legal,rng,random=False):
  alt=np.where(legal&(np.arange(4)!=base))[0].tolist() or [base];opts=[(int(u),v) for u in alt for v in range(4)];rs=self.rows[-420:];ix=[]
  if rs:
   feat=np.stack([q['sig'] for q in rs]);dist=((feat-sg)**2).mean(1);ix=np.argsort(dist,kind='stable')[:max(12,int(np.sqrt(len(rs))*2))]
  ranks=[];pred=[]
  for u,v in opts:
   loc=[rs[j] for j in ix if rs[j]['u']==u and rs[j]['v']==v];e=np.array([q['effects'] for q in loc],float).reshape(-1,4);n=len(loc);pos=(e.sum(0)+1)/(n+4);sample=rng.beta(e.sum(0)+1,n-e.sum(0)+3);ranks.append(float(np.max(sample[:3])));pred.append((pos.tolist(),[int(q['root']) for q in loc[-3:]],n))
  i=int(rng.integers(len(opts))) if random else int(np.argmax(ranks));p,mem,n=pred[i];return dict(u=opts[i][0],v=opts[i][1],event_p=p,memory=mem,neighbors=n,random=bool(random))
 def propose(self):
  self.generation+=1;seq=self.rows;seed=self.seed+73*self.generation;rng=np.random.default_rng(seed)
  if len(seq)>self.cap:seq=[seq[i] for i in np.sort(rng.choice(len(seq),self.cap,replace=False))]
  F=[q for q in seq if not q['fold']];S=[q for q in seq if q['fold']];self.draft=None;self.refine=None;self.last=dict(search_rows=len(seq),late_fit=len(F),early_fit=len(S),candidates=0,unscorable=0)
  if not F or not S:return
  af={}
  for v in range(4):
   z=[];d=[]
   for q in F:
    if v!=q['v']:continue
    for a in range(2):
     if q['nom'][a]<0:continue
     z.append(q['z'][a]);d.append(q['Y'][2*a+1]-q['Y'][2*a])
   g=learn_guard(np.array(z),d,seed+v) if z else None
   if g:af[v]=g[0]
  X=np.stack([q['x'] for q in S]);old=np.array([estimate(q,self.ret) for q in S],object);self.last['unscorable']=int(np.sum(old==None));V=-1.;best=None
  for u in (-1,0,1,2,3):
   for v in (-1,0,1,2,3):
    if u<0 and v<0:continue
    for cond in ([False,True] if v in af and af[v] else [False]):
     g5=af[v] if cond else [];ii=[];d=[]
     for j,q in enumerate(S):
      if old[j] is None or (u>=0 and (q['u']!=u or u==q['base'])) or (v>=0 and q['v']!=v):continue
      av=int(u>=0);late=int(v>=0 and q['nom'][av]>=0 and match(g5,q['z'][av]));ii.append(j);d.append(q['Y'][2*av+late]-old[j])
     if len(ii)<3:continue
     res=learn_guard(X[ii],d,seed) 
     if not res:continue
     gate,stat=res;self.last['candidates']+=1;sel=inside(gate,X[ii]);ids=np.asarray(ii)[sel];dd=np.array(d)[sel];pos=ids[dd>0];neg=ids[dd<0];assert len(pos);val=stat['index'];rec=dict(u=u,v=v,gate=gate,after=g5,extra=[],generation=self.generation,support=stat,positive_witness=int(S[int(pos[0])]['root']),negative_witness=int(S[int(neg[0])]['root']) if len(neg) else None)
     if val>V+1e-10:V=val;best=rec
  self.draft=best;self.refine=copy.deepcopy(best)
 def challenge(self,x,delta):
  self.refine=copy.deepcopy(self.draft)
  if not self.draft or not len(delta):return 'no_new_evidence'
  d=np.array(delta);self.refine['challenge']=dict(n=len(d),help=int((d>0).sum()),hurt=int((d<0).sum()))
  if not np.any(d<0):return 'unchanged'
  if not np.any(d>0):self.refine=None;return 'withdraw'
  g=learn_guard(np.asarray(x),d,self.seed+self.generation)
  if g and g[0]:self.refine['extra']=g[0];return 'restrict'
  return 'unchanged'
 def rules(self,which):
  r=self.draft if which=='draft' else self.refine if which=='refine' else None
  return ([r]+self.ret) if r is not None else self.ret
 def keep(self,which):
  if which!='ret':
   r=self.rules(which);self.ret=list(r)
  self.arch.append((self.generation,which))

