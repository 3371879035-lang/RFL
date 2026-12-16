"""Learned interpretation of factual test receipts. No simulator, policy truth or future labels at deployment."""
import numpy as np
def summary(trace):
 tr=trace['tr'];sub=np.asarray(trace['sub'])[4:];ss=np.asarray([z[0] for z in tr[4:]],float);n=np.array([z[1] for z in tr[4:]]);di=np.array([z[2] for z in tr[4:]])
 return np.r_[np.arcsinh(ss[-1])/2,np.arcsinh(ss.mean(0))/2,np.arcsinh(ss.max(0)-ss.min(0))/2,np.eye(4)[sub].mean(0),np.eye(4)[di].mean(0),np.mean(sub!=di),np.mean(n!=di),len(di)/14]
def contrast(l,r):
 a,b=l['tr'][4:],r['tr'][4:];L=min(len(a),len(b));di=np.array([a[i]!=b[i] for i in range(L)]);req=np.array([l['sub'][4+i]!=r['sub'][4+i] for i in range(L)]);return np.r_[summary(l)-summary(r),di.mean(),req.mean(),(np.argmax(di)+1)/(L+1) if di.any() else 0.,float(len(a)!=len(b))]
def design(m,C,R,idx,pairs,first):
 pp=np.asarray(pairs);a,b=pp.T;D=np.eye(7)[a]-np.eye(7)[b];cv=D@C;den=(cv*D).sum(1)+(D@R*D).sum(1);mu=D@m;dy=first[a]-first[b];post=m+cv/den[:,None]*(dy-mu)[:,None];rows=np.stack((np.ones_like(dy),dy,dy==0,np.abs(dy),mu,dy-mu,(cv*D).sum(1),den),1);f=np.column_stack((rows,np.eye(7)[a],np.eye(7)[b],np.broadcast_to(m-m[0],(len(a),7)),cv/den[:,None],post-post[:,:1],np.broadcast_to(np.array(idx)==np.arange(7),(len(a),7))))
 return post,f
def extra(f,ev):
 # Equal-size information-free expansion (fixed random features of scalar/context) and factual expansion use the same ridge penalty.
 w=np.random.default_rng(402451).normal(size=(f.shape[1],42))/np.sqrt(f.shape[1]);pl=np.tanh(f@w);assert ev.shape[1]==pl.shape[1]
 return np.column_stack((f,ev)),np.column_stack((f,pl))
class LS:
 def __init__(self):self.A=None;self.b=None;self.n=0
 def add(self,f,t,w):
  A=f.T@(w[:,None]*f);b=f.T@(w[:,None]*t)
  if self.A is None:self.A=A;self.b=b
  else:self.A+=A;self.b+=b
  self.n+=1
 def seal(self,r):return np.linalg.solve(self.A+r*np.eye(len(self.A)),self.b)
def getpost(orig,f,ev,weights):
 a,b=extra(f,ev);ans=[orig];ans.extend(orig+x@w-(x@w)[:,:1] for x,w in zip((f,a,b),weights));return ans

