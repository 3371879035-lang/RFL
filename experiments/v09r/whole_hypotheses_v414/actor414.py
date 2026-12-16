"""NumPy action generator and finite-horizon trial planner. No simulator, truth labels, or human-specified cause classes."""
from functools import lru_cache
from features414 import *
U=np.arange(-2,3,dtype=int);PICK=np.eye(5)[DU+2];ARMS=('whole','committed','atomic','greedy','repeat','uniform','v411')
def softmax(x):
 z=np.exp(x-x.max(axis=-1,keepdims=True));return z/z.sum(axis=-1,keepdims=True)
def observe(w,P,j,out):
 t=w*P[:,j,int(out)];return t/t.sum()
@lru_cache(maxsize=256)
def kernel(m,q,u0):
 a=np.arange(m)[:,None,None,None];b=np.arange(m)[None,None,:,None];t=U[None,:,None,None]+(a==q)*u0;nt=1+(a==q).astype(int)
 u=U[None,None,None,:];tb=u+(b==q)*u0;nb=1+(b==q).astype(int)
 return np.where(a==b,np.where(t+u>0,a,m),np.where((tb>0)&(tb*nt>t*nb),b,np.where(t>0,a,m))).astype(np.int16)
def plan(P,w,q,u0):
 # p[z,a,o], w after the common q. J[a,o,b] is *joint* mass-weighted held utility, not a hypothetical measured result.
 Z,m,O=P.shape;K=kernel(m,q,u0);mu=P@DU;g=P@PICK;tail=np.concatenate((mu,np.zeros((Z,1))),1)
 H=np.stack([(tail[z][K]*g[z][None,None,:,:]).sum(3) for z in range(Z)],axis=2)
 mass=(P*w[:,None,None]).transpose(1,2,0)
 J=np.einsum('aoz,aozb->aob',mass,H[:,DU+2,:,:],optimize=False)
 branch=J.argmax(2);two=J.max(2).sum(1);fixed=J.sum(1);blind=fixed.argmax(1)
 immediate=np.einsum('aoz,za,ao->a',mass,mu,(DU[None,:]+((np.arange(m)==q)*u0)[:,None]>0))
 return dict(a=int(two.argmax()),g=int(immediate.argmax()),branch=branch,fixed=blind,values=two,imm=immediate,info=np.maximum(0,two-fixed.max(1)),J=J)
class Actor:
 def __init__(self,f):
  with np.load(f,allow_pickle=False) as a:self.w={n:a[n] for n in a.files}
 def law(self,ctx,X):
  d=self.w;c=np.tanh(((ctx-d['cm'])/d['cs'])@d['cw']+d['cb']);pi=softmax(c@d['pw']+d['pb'])
  x=np.concatenate([np.tile(c,(len(X),1)),(X-d['xm'])/d['xs']],1)
  f=np.tanh(x@d['aw']+d['ab']);f=np.tanh(f@d['bw']+d['bb']);p=softmax((f@d['ow']+d['ob']).reshape(len(X),4,16)).transpose(1,0,2)
  return pi,p

