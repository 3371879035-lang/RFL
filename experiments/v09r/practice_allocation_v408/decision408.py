"""Policy has no simulator, root ID, future tapes, or hidden cause. All inputs are public prior history/receipts."""
import numpy as np
E4=np.eye(4)
class Fit:
 def __init__(self,d):
  self.A=4.*np.eye(d);self.b=np.zeros(d);self.w=np.zeros(d);self.n=0;self.total=0.
 def update(self,parts):
  if not parts:return
  x=np.vstack([v[0] for v in parts]);y=np.concatenate([v[1] for v in parts]);a=np.concatenate([v[2] for v in parts])
  self.A+=(x.T*a)@x;self.b+=x.T@(a*y);self.w=np.linalg.solve(self.A,self.b);self.n+=len(parts);self.total+=sum(a)
class Case:
 def __init__(self,X,p,v,opts,q):
  self.X=X[:4];self.p=p[:4];self.v=v[:4];self.o=np.array(opts[:4],int);self.q=q
  self.static=np.column_stack([self.X,self.v,self.p[:,1]])
 def relations(self,q):
  a=self.o;return np.column_stack((np.ones(4),np.arange(4)==q,a[:,1]==a[q,1],a[:,2]==a[q,2],np.exp(-np.abs(a[:,0]-a[q,0])/4)))
 @staticmethod
 def fact(o,process):
  return np.r_[1.,(E4[int(o[0])] if process else np.zeros(4)),float(o[1]),float(o[2])]
 def phi(self,h,process):
  def evidence(row):
   q,o=row;return (self.relations(q)[:,:,None]*self.fact(o,process)[None,None,:]).reshape(4,-1)
  a=evidence(h[0]);b=np.zeros_like(a)
  for ob in h[1:]:b+=evidence(ob)
  agreement=np.zeros((4,4))
  if len(h)==3:
   (j,o),(l,v)=h[1:];mask=(np.arange(4)==j)&(j==l)
   agreement[:,0]=mask;agreement[:,1]=mask*abs(o[1]-v[1]);agreement[:,2]=mask*o[1]*v[1]
   agreement[:,3]=mask*(o[0]==v[0]) if process else 0
  return np.column_stack((self.static,a,b,agreement))
 def ranking(self,h,fit,process):return self.v[:,1]+self.phi(h,process)@fit.w
 def training_rows(self,h,y,pair_idx,weight,process):
  ix=np.array(pair_idx,dtype=int);X=self.phi(h,process)[ix];return X,np.asarray(y)[ix]-self.v[ix,1],np.full(len(ix),weight/len(ix))
 def dphi(self,qobs,a,cobs,k,first,second,process):
  q=self.q;oa=self.o[a];ok=self.o[k];sig=np.r_[first[a],first[k],second[a],second[k],second[a]-second[k],first[a]-first[k],
    abs(second[a]-first[a]),abs(second[k]-first[k]),(a==q),(k==q),oa[1:]==ok[1:],abs(oa[0]-ok[0])/16]
  term=self.fact(cobs,process)
  # Condition the value of testing twice on what was actually observed, not on unobserved alternative receipts.
  return np.r_[1.,self.X[a,:5],self.X[a,29:37],self.X[k,29:37],self.v[a],self.v[k],sig,self.fact(qobs,process),term,
      term*np.tanh(2*(second[a]-second[k])),term*float(a==q)]
def shape():
 c=Case(np.zeros((5,81)),np.zeros((5,2,4)),np.zeros((5,2)),[(4,0,1),(5,1,2),(6,2,3),(7,3,1)],0);o=[0,0,0];n=c.phi([(0,o)],True).shape[1];d=c.dphi(o,0,o,1,np.zeros(4),np.zeros(4),True).size;return n,d
def other(v,a):return max((j for j in range(4) if j!=a),key=lambda j:float(v[j]))
def keep(scores,tried):
 choices=sorted(set(tried));n=max(choices,key=lambda j:float(scores[j]));return int(n) if scores[n]>0 else -1
def emp(a,u1,b,u2):
 if a==b:return a if u1+u2>0 else -1
 return max([(0,-1),(u1,a),(u2,b)],key=lambda z:z[0])[1]
class Mind:
 def __init__(self):
  n,d=shape();self.read=Fit(n);self.route=Fit(d);self.dy=0.;self.nr=0
 def allocate(self,vec):return bool(vec@self.route.w>=0)
 def constant(self):return self.dy>=0
 def add_routes(self,rows):
  self.route.update([(x[None,:],np.array([y]),np.ones(1)) for x,y in rows]);self.dy+=sum(y for x,y in rows);self.nr+=len(rows)

