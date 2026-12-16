from predict440 import *
class Decisions:
 def __init__(self):
  self.primary=Head();o=W/'fit';self.sub=rd(o/'calibration.json');self.ms=[]
  for loss,mark,name,sha in self.sub['selected']:
   assert dig(o/name)==sha
   with np.load(o/name) as ff:self.ms.append(dict(ff))
  self.mu=np.array(self.sub['mu']);self.center=np.array(self.sub['center']);self.beta=np.array(self.sub['beta'])
 def read(self,x,q):
  primary=self.primary.read(x,q);oo=np.stack([members(x,q,m,self.primary.sc) for m in self.ms]).astype('f8');p=oo[:,:,0].mean(0);pos=(oo[:,:,0]*oo[:,:,1]).mean(0);neg=(oo[:,:,0]*oo[:,:,2]).mean(0);t=oo[:,:,3].mean(0);c=oo[:,:,4].mean(0);sub=np.c_[p,pos,neg,t,c,pos-neg+t]
  cal=self.mu+(np.c_[pos-neg,t]-self.center)@self.beta
  return primary,sub,cal

