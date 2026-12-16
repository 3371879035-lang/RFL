"""Frozen controller uses public failure x and its own purchased receipts, no simulator or future perturbations."""
from pathlib import Path
import numpy as np
EDGE=((0,1),(2,3),(0,2),(1,3));V=np.array([i//3-i%3 for i in range(9)])
def soft(a):
 a=np.exp(a-np.max(a));return a/a.sum()
def normal(w):return w/w.sum()
def jud(H,U,w):return dict(h=np.einsum('k,kjh->jh',w,H).tolist(),uv=(w@U).tolist())
class Model:
 def __init__(self,paths):
  self.members=[]
  for f in paths:
   with np.load(f) as z:self.members.append({k:v.astype('f8') for k,v in z.items()})
  self.L=np.concatenate([r['L'] for r in self.members]);self.C=np.concatenate([r['C'] for r in self.members]);self.H=np.concatenate([r['H'] for r in self.members]);self.U=self.C@V
 def prior(self,x):
  w=[]
  for a in self.members:
   y=(np.array(x)-a['mu'])/a['sd']
   for l in range(2):y=np.tanh(y@a['W'+str(l)]+a['b'+str(l)])
   w.append(soft(y@a['W2']+a['b2'])/len(self.members))
  return np.concatenate(w)
 def propose(self,x,uniform):
  w=self.prior(x);qs=[]
  for d in range(4):
   j=d//2;J=(w[:,None]*self.H[:,j,:]).T@self.L[:,d];p=J.sum(0);h=J.sum(1);cond=J/h[:,None];inds=J>0
   info=float((J[inds]*np.log(J[inds]/(h[:,None]*p[None,:])[inds])).sum());a=cond.reshape(4,9,12)
   qs.append(dict(info=info,h=h.tolist(),pz=p.tolist(),joint_given_h=cond.tolist(),process=a.sum(1).tolist(),outcome=a.sum(2).tolist()))
  dstar=int(np.argmax([q['info'] for q in qs]));return w,dict(chosen=dstar,uniform=int(uniform),hypotheses=qs,prior=jud(self.H,self.U,w),ordinary_first=self.nom(w))
 def nom(self,w):return int(np.argmax(w@self.U))+1
 def reading(self,w,d,z,how):
  if how=='blind_receipt':return w.copy()
  lik=self.L[:,d,z] if how=='joint' else self.L[:,d].reshape(len(w),9,12).sum(2)[:,z//12]
  return normal(w*lik)
 def whole(self,w,v,c):return normal(w*self.C[:,v-1,c])
 def judge(self,w):return jud(self.H,self.U,w)
 def finish(self,w,v,c):
  a=self.whole(w,v,c);j=self.judge(a);return dict(final=j,act=(v if j['uv'][v-1]>0 else 0))
BRANCH=('active','uniform','terminal','masked','ordinary','repeat')
def nominations(model,w,plan,z,c):
 out={};prior=plan['ordinary_first']
 for name,d,mode in [('active',plan['chosen'],'joint'),('uniform',plan['uniform'],'joint'),('terminal',plan['chosen'],'terminal'),('masked',plan['chosen'],'blind_receipt')]:
  a=model.reading(w,d,z[d],mode);out[name]=(a,model.nom(a))
 a=model.whole(w,prior,c[prior]);out['ordinary']=(a,model.nom(a));out['repeat']=(None,3)
 return out

