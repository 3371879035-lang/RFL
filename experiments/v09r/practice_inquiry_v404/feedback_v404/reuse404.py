"""Ordinary actor with proposals from actual earlier whole trials. All method inputs available at the current public prefix."""
import numpy as np
E4=np.eye(4); E7=np.eye(7);E3=np.eye(3)
proj=np.random.default_rng(404429).normal(0,1/np.sqrt(73),(73,12))
def pub(x):return np.arcsinh(np.array(x,dtype=float))/2
def ctx(x,g,source,track):
 v=pub(x);return np.r_[v,np.eye(2)[int(g!=1)],np.eye(8)[source],int(track=='T')],np.tanh(v@proj)
def typ(m):return int(m[1]) if isinstance(m[1],int) else 2
def desc(m,slot):return np.r_[E4[m[0]],E3[typ(m)],E7[slot]]
class Bank:
 def __init__(self,rows):
  self.rows=rows;self.X=np.asarray([pub(r['x']) for r in rows]);self.scale=np.sqrt(1+np.var(self.X,axis=0)) if rows else np.ones(73)
 def propose(self,x,g,menu,legal,cap):
  if not self.rows:return []
  distances=np.mean(np.square((self.X-pub(x))/self.scale),axis=1)
  # Geometry knows observed context and goal, not which past edit "worked".
  distances+=np.array([float(z['g']!=g) for z in self.rows]);group={};where=[]
  for i0 in np.argsort(distances,kind='stable'):
   i=int(i0);z=self.rows[i];p,tt,a,b=z['key'];m=menu[p]
   if tt==4 and m[0]==a and not legal[b]:continue
   key=(*m,tt,a,b)
   if key not in group:
    if len(where)>=cap:continue
    where.append(key);group[key]=[]
   group[key].append(i)
  out=[]
  for key in where:
   ids=group[key];i=ids[0];z=self.rows[i];dd=distances[ids];wt=1/(.05+dd);wt/=wt.sum();f=np.array([self.rows[u]['f'] for u in ids]);p,tt,a,b=z['key']
   out.append(dict(p=p,t=tt,a=a,b=b,donor=z['root'],near=float(dd[0]),e=np.r_[f[0],wt@f,np.log1p(len(ids))/5],support=int(f[0,0]),n=len(ids),retained=bool(any(q[0]>0 for q in f))))
  return out
def design(x,g,source,track,menu,edits):
 c,l=ctx(x,g,source,track);ids=[];seen=set()
 for i,m in enumerate(menu):
  k=tuple(m)
  if k not in seen:ids.append(i);seen.add(k)
 BP=np.array([np.r_[1,c,desc(m,i),np.outer(l,desc(m,i)).ravel()] for i,m in enumerate(menu)])
 SX=[];RX=[]
 for z in edits:
  p,t,a,b=z['p'],z['t'],z['a'],z['b'];m=menu[p];op=np.r_[desc(m,p),t/14,t==4,E4[a],E4[b],a==m[0]]
  s=np.r_[1,c,op,np.outer(l,op[-11:]).ravel(),z['near']];SX.append(s);ec=z['e'];RX.append(np.r_[s,ec,ec*z['near'],np.outer(l[:4],ec).ravel()])
 return ids,BP,np.array(SX),np.array(RX)
class Head:
 def __init__(self,rows,seed):
  X=np.concatenate([x for x,y in rows]);Y=np.concatenate([y for x,y in rows]);w=np.concatenate([np.full(len(y),1./len(y)) for x,y in rows])
  self.B=np.linalg.solve(X.T@(w[:,None]*X)+5*np.eye(X.shape[1]),X.T@(w*Y));rng=np.random.default_rng(seed);self.L=rng.normal(0,.07,(X.shape[1],32));self.R=np.zeros(32);self.steps=140
  err=Y-X@self.B
  for _ in range(self.steps):
   ii=rng.choice(len(w),size=256,p=w/w.sum());xx=X[ii];h=np.tanh(xx@self.L);dy=(h@self.R-err[ii])/len(ii);lw=xx.T@((dy[:,None]*self.R)*(1-h*h));self.R-=.035*(h.T@dy+.001*self.R);self.L-=.035*(lw+.001*self.L)
 def __call__(self,x):return x@self.B+np.tanh(x@self.L)@self.R
class Transfer:
 def __init__(self,b,s,r):self.b=b;self.s=s;self.r=r
 def choose(self,x,g,i,k,menu,edits,draw):
  ids,B,S,R=design(x,g,i,k,menu,edits);bp=self.b(B);best=max(ids,key=lambda a:bp[a]);z=dict(base=best,inherited=0)
  if not edits:return dict(**z,rich=best,struct=best,parent_of_rich=best,nearest=best,uniform=best)
  ps=np.array([a['p'] for a in edits]);P=bp[ps]
  for name,ds in [('rich',self.r(R)),('struct',self.s(S))]:
   loc=int(np.argmax(P+ds));z[name]=7+loc if P[loc]+ds[loc]>bp[best] else best
  f=z['rich'];z['parent_of_rich']=edits[f-7]['p'] if f>=7 else f
  match=next((j for j,v in enumerate(edits) if v['support']),None);z['nearest']=7+match if match is not None else best;z['uniform']=7+draw;return z
