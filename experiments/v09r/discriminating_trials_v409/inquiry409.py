"""History-conditioned experiment proposal. No environment, root ID oracle or unseen receipt enters a decision."""
import numpy as np
import hashlib
from history409 import labels,symbol,L,M,rfeat
from learner407 import design
def features(x,w,glob):
 y=x@w;p=np.maximum(y[...,:L],0)+.20*glob;p/=p.sum(-1,keepdims=True)
 # Match actions in public decision time, request identity, observed local state and learned response space.
 emb=np.concatenate([x[...,2:4],x[...,5:13],x[...,29:37]/np.sqrt(8),np.sqrt(p),y[...,L,None]],axis=-1)
 return p,y[...,L],emb
class Bank:
 def __init__(self,ids,R,X,Y,w):
  self.ids=ids;self.R=R;self.w=w;self.p,self.u=labels(Y)
  cnt=self.p.sum(axis=(0,1))*3;self.glob=(cnt+1)/(cnt.sum()+L)
  _,_,self.embedding=features(X,w,self.glob)
 @classmethod
 def load(cls,path):
  with np.load(path,allow_pickle=False) as f:return cls(*[f[k] for k in ('ids','R','X','Y','w')])
 def scene(self,root,x):
  p,v,emb=features(x,self.w,self.glob);diff=(self.R-root)**2
  dd=2*diff[:,0]+diff[:,1]+diff[:,2:34].sum(1)/8+diff[:,34:].sum(1)
  ii=np.argsort(dd,kind='stable')[:24];dist=dd[ii];t=max(.04,float(np.median(dist)));prior=np.exp(-(dist-dist.min())/t);prior/=prior.sum()
  ds=np.sum((emb[None,:,None,:]-self.embedding[ii,None,:,:])**2,axis=-1);align=ds.argmin(2);near=np.take_along_axis(ds,align[:,:,None],axis=2)[:,:,0];row=ii[:,None]
  lam=np.exp(-.5*near);alpha=.75*lam[:,:,None];laws=alpha*self.p[row,align]+(1-alpha)*p[None,:,:]
  beta=2*lam/3;val=beta*self.u[row,align]+(1-beta)*v[None,:]
  return Scene(x,self.ids[ii],prior,laws,val,near,align)
 def from_public(self,tr,g,options):return self.scene(rfeat(tr,g),design(tr,g,options))
class Scene:
 def __init__(self,x,ids,w,p,v,near,align):
  self.ids=ids;self.w=w;self.p=p;self.v=v;self.align=align;self.prior=w@v;self.direct=int(np.argmax(self.prior));self.marg=np.einsum('r,rqo->qo',w,p)
  self.joint=np.einsum('r,rqo,ra->qoa',w,p,v,optimize=True)
  self.cond=self.joint.argmax(2);self.qval=self.joint.max(2).sum(1);top=self.direct
  self.voi=self.qval-self.prior.max();self.info=np.einsum('r,rqo->q',w,p*np.log(p/self.marg));self.switch=(self.marg*(self.cond!=top)).sum(1)
  sd=np.sqrt(np.maximum(0,w@(v**2)-self.prior**2));ent=-(self.marg*np.log(self.marg)).sum(1);focus=np.sum(self.marg**2,axis=1);pm=w@np.eye(M)[v.argmax(1)];mx=v.max(1)
  pair= (x[:,5:13]*x[top,5:13]).sum(1)/2;info=self.info
  f=np.column_stack((50*self.voi,info,self.switch,self.prior,sd,pm,ent,focus,near.T@w,top==np.arange(M),
               x[:,2:4],x[:,5:13],x[:,29:37],pair,np.abs(x[:,2]-x[top,2]),self.switch*sd,info*sd,info*self.switch,
               20*self.voi*x[:,1],self.switch*x[:,1],50*self.voi*(1+ent),self.prior[top]-self.prior,(w@mx)-self.prior))
  self.f=f-f.mean(axis=0)
 def proposals(self,residual,random_q):
  score=self.qval+(self.f@residual if residual is not None else 0.)
  return {'learned':int(np.argmax(score)),'decision_value':int(np.argmax(self.qval)),'information':int(np.argmax(self.info)),'uniform':int(random_q),
          'direct_repeat':self.direct,'mask_receipt':int(np.argmax(score))}
 def update(self,q,obs):
  o=symbol(obs);post=self.w*self.p[:,q,o]/self.marg[q,o];return int(self.cond[q,o]),post
 def forecast(self,q):
  # Issued BEFORE seeing the chosen result: two public observable possibilities with different predicted actions if possible.
  order=np.argsort(-self.marg[q],kind='stable');a=int(order[0]);others=[int(z) for z in order[1:] if self.cond[q,z]!=self.cond[q,a]]
  zlist=[a]+(others[:1] if others else []);return [[z,float(self.marg[q,z]),int(self.cond[q,z])] for z in zlist]
 def digest(self):
  d=hashlib.sha256()
  for a in (self.ids,self.w,self.marg,self.cond,self.qval,self.info):d.update(np.ascontiguousarray(np.round(a,10)).tobytes())
  return d.hexdigest()
class Teacher:
 def __init__(self):self.A=None;self.b=None;self.w=None;self.n=0
 def add(self,rows):
  if not rows:return
  x=np.concatenate([r[0] for r in rows]);ys=np.concatenate([r[1]-r[1].mean()-(r[2]-r[2].mean()) for r in rows])
  if self.A is None:self.A=4*np.eye(x.shape[1]);self.b=np.zeros(x.shape[1])
  self.A+=x.T@x/M;self.b+=x.T@ys/M;self.w=np.linalg.solve(self.A,self.b);self.n+=len(rows)

