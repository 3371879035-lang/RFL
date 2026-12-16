from common440 import *
def actfun(x):
 return x/(1+np.exp(-np.clip(x,-60,60)))
def members(x,q,m,sc):
 # input may be batchable; deployment always has exactly its own h and legal question descriptors
 x=np.clip((x-sc['xm'])/sc['xs'],-7,7);q=np.clip((q-sc['qm'])/sc['qs'],-7,7)
 a=actfun(x@m['a']+m['ab']);b=actfun(q@m['b']+m['bb'])
 cc=np.concatenate([np.broadcast_to(a[...,None,:],(*b.shape[:-1],a.shape[-1])),b],-1);v=actfun(cc@m['c']+m['cb'])@m['e']+m['eb']
 p=1/(1+np.exp(-np.clip(v[...,0],-60,60)));benefit=np.logaddexp(0,v[...,1:3])*sc['fac'];delay=v[...,3]*sc['ds']+sc['dm'];steps=v[...,4]*sc['cs']+sc['cm'];gain=p*(benefit[...,0]-benefit[...,1])+delay
 return np.stack([p,benefit[...,0],benefit[...,1],delay,steps,gain],-1)
class Head:
 def __init__(self):
  folder=W/'fit';self.lock=rd(folder/'lock.json');self.fixed=self.lock['global_query'];self.ms=[]
  with np.load(folder/'scale.npz') as f:self.sc=dict(f)
  for m in self.lock['selected']:
   f=folder/m['name'];assert dig(f)==m['sha']
   with np.load(f) as z:self.ms.append(dict(z))
 def read(self,x,q):
  # Average member utilities, not product of mean probabilities and mean conditional utilities.
  z=np.stack([members(x,q,m,self.sc) for m in self.ms]);p=z[:,:,0].mean(0);plus=(z[:,:,0]*z[:,:,1]).mean(0);minus=(z[:,:,0]*z[:,:,2]).mean(0);delay=z[:,:,3].mean(0);steps=z[:,:,4].mean(0)
  return np.c_[p,plus,minus,delay,steps,plus-minus+delay].astype('f8')
def choice(pred):return int(np.argmax(np.r_[0.,pred[:,-1]]))

