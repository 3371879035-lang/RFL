"""Public-only conditional outcome learner. No simulator, recipient IDs or future results."""
import numpy as np
from reuse404 import design,pub,proj
def facts(ref,bit,g):
 loss=bool(ref&~bit);won=bool((bit&~ref)&g) and not loss
 return np.array([won,loss,bool(bit&g)],float)
def u(y):return y[...,0]-y[...,1]
def O(v,n):return np.eye(n)[int(v)]
def ty(m):return m[1] if isinstance(m[1],int) else 2
def ds(m):return np.r_[O(m[0],4),O(ty(m),3)]
class Static:
 def __init__(self,x,g,menu,edits,reader):
  self.g=g;self.menu=menu;ids,B,S,R=design(x,g,0,'U',menu,edits);p=reader.b(B);self.b=max(ids,key=lambda i:p[i]);self.z=None
  if len(edits):
   ev=p[[q['p'] for q in edits]]+reader.r(R);k=int(np.argmax(ev));self.z=edits[k];self.p=int(self.z['p']);ee=ev[k]
  else:self.p=self.b;ee=p[self.b]
  b,a=self.b,self.p;z=self.z;self.same=menu[b]==menu[a];self.key=None if z is None else (g,menu[a][0],ty(menu[a]),z['t'],z['a'],z['b'])
  v=np.tanh(pub(x)@proj);mv=np.array([0.,0.,0.,0.]) if z is None else np.array([z['near'],z['e'][0],z['e'][1],z['e'][6]])
  self.loc=v.copy();self.pr=np.array([p[b],p[a],ee],float);self.op=np.zeros(11) if z is None else np.r_[z['t']/14,O(z['a'],4),O(z['b'],4),z['b']==menu[a][0],mv[0]]
  self.cx=np.r_[1.,v,float(g!=1),ds(menu[b]),ds(menu[a]),self.same,self.op,mv,self.pr]
  self.unique=[0]+([] if self.same else [1])+([2] if z is not None else [])
 def features(self,mem):
  rows=[];mo=mem
  for i,j in enumerate([self.b,self.p,self.p]):
   edit=i==2 and self.z is not None
   rows.append(np.r_[1.,self.loc, self.g!=1,ds(self.menu[j]),float(edit),self.pr[i],self.op*edit,mo*edit,
                    self.loc[:6]*self.pr[i],self.loc[:6]*edit])
  return np.array(rows)
class Experience:
 def __init__(self):self.D={};self.n=0
 def add(self,c,v):
  if c.key is None:return
  self.D.setdefault(c.key,[]).append((c.loc.copy(),np.asarray(v).copy()));self.n+=1
 def read(self,c):
  q=self.D.get(c.key,[])
  if not q:return np.zeros(5)
  X=np.array([v[0] for v in q]);d=np.mean((X-c.loc)**2,axis=1);idx=np.argsort(d,kind='stable')[:12];wt=1/(.05+d[idx]);M=np.array([q[i][1] for i in idx]);return np.r_[np.average(M,axis=0,weights=wt),np.log1p(len(idx))/3]
def choose(scores,ids):return int(max(ids,key=lambda i:scores[i]))
class Moments:
 def __init__(self,dim,n,pen=14.):
  self.A=np.eye(dim)*pen;self.B=np.zeros((dim,n));self.W=np.zeros((dim,n));self.n=0
 def add(self,x,y,w=1.):
  self.A+=np.outer(x,x)*w;self.B+=np.outer(x,y)*w;self.n+=1
 def seal(self):self.W=np.linalg.solve(self.A,self.B)
def anchor(c):
 a=c.pr
 return np.stack([np.maximum(a,0),np.maximum(-a,0),np.zeros(3)],1)
def local(a,b,t,rule):
 def s(v,j):return np.asarray(v['tr'][j][0],float) if j<len(v['tr']) else None
 out=[]
 for j in (t,t+1,t+3):
  v,w=s(a,j),s(b,j)
  out.extend(np.zeros(10) if v is None or w is None else np.r_[1.,np.tanh((v-w)/3)])
 tt,ch,sg=rule;v,w=s(a,tt),s(b,tt)
 sign=0 if v is None or w is None else 2+int(v[ch]>w[ch])-int(v[ch]<w[ch])
 return np.r_[out,O(sign,4),int(sign==sg),np.tanh((len(a['tr'])-len(b['tr']))/3),a['tr']!=b['tr']]
def witness(c,trip,ref,rule):
 y=np.stack([facts(ref,v['bit'],c.g) for v in trip]);t=c.z['t']
 return y,np.stack([local(trip[1],trip[0],t,rule),local(trip[2],trip[1],t,rule)]),int(t<len(trip[1]['sub']) and trip[1]['sub'][t]==c.z['a'])
def blocks(c,mem,obs,rich):
 y,l,touch=obs;pieces=[]
 X=c.cx;common=np.r_[1.,y[0],X[:14]]
 for j,(i,k) in enumerate([(1,0),(2,1)]):
  diff=y[i]-y[k];l0=l[j] if rich else np.zeros(l.shape[1]);q=np.r_[X,mem,diff,y[i],y[k],l0,touch if rich and j else 0.,diff[0]*X[1:7],diff[1]*X[1:7],l0[-3:]*X[-1]]
  pieces.append(q)
 return common,pieces
def factor(c,mem,obs,rich):
 cm,ds0=blocks(c,mem,obs,rich);p,e=ds0;z=p*0
 A=np.array([np.r_[cm,z,z],np.r_[cm,p if not c.same else z,z],np.r_[cm,p if not c.same else z,e]])
 return A,obs[0]
def router_x(c,mem,first,y):
 return np.r_[c.cx,mem,O(first,3),y,c.pr-c.pr[first],y[1]*c.loc[:6]]
class Controller:
 def __init__(self,F,Q,R):
  self.pre=Moments(F,3,12.);self.rich=Moments(Q,3,22.);self.scalar=Moments(Q,3,22.);self.r0=Moments(R,1,25.);self.r1=Moments(R,1,25.);self.adv=Moments(R,1,45.)
 def prevalue(self,c,mem,W=None):
  X=c.features(mem);return anchor(c)+X@(self.pre.W if W is None else W)
 def postvalue(self,c,mem,obs,rich):
  X,Y=factor(c,mem,obs,rich);return Y+X@(self.rich.W if rich else self.scalar.W)
 def preadd(self,c,mem,k,Y,w=1):self.pre.add(c.features(mem)[k],Y-anchor(c)[k],w)
 def postadd(self,c,mem,obs,k,Y,w=1):
  for rich,head in [(True,self.rich),(False,self.scalar)]:
   X,M=factor(c,mem,obs,rich);head.add(X[k],Y-M[k],w)
 def seal(self):
  for a in (self.pre,self.rich,self.scalar,self.r0,self.r1,self.adv):a.seal()
 def route(self,X):return float((X@self.adv.W)[0])
 def routeadd(self,x,d,p,y):
  v0=float((x@self.r0.W)[0]);v1=float((x@self.r1.W)[0]);mu=v1-v0+((y-v1)/p if d else -(y-v0)/(1-p))
  self.adv.add(x,[mu]);(self.r1 if d else self.r0).add(x,[y])
def fresh_adjust(X,pred,observed):
 # Transient kernel conditioning; the last two examples are from actually visited neighbouring/other tasks.
 H=np.stack([z[0] for z in observed]);N=np.sqrt(1+np.sum(H*H,1));T=np.sqrt(1+np.sum(X*X,1));H=H/N[:,None];K=(X/T[:,None])@H.T;K=K**3;L=(H@H.T)**3
 return pred+K@np.linalg.solve(.65*np.eye(len(H))+L,np.array([z[1] for z in observed]))

