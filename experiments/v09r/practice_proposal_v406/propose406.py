"""A hypothesis is a possible replacement at an actually observed request. No simulator or future labels here."""
import numpy as np
from collections import Counter
def features(tr,t,g,local):
 v=np.asarray(tr[t][0][:9],float);d=v-np.asarray(tr[t-1][0][:9],float);z=np.array([1.,float(g!=1),t/14.,len(tr)/20.,(t-4)/max(1,len(tr)-4)])
 return np.r_[z,np.tanh(v/4),np.tanh(d/3)] if local else z
def options(ep,legal):
 return [(t,int(a),b) for t,a in enumerate(ep['sub']) if t>=4 for b in range(4) if b!=a and (t!=4 or legal[b])]
class Evidence:
 def __init__(self):
  self.h={};self.seen=Counter();self.n=0
 def observe(self,tr,g,t,a,b,y):
  for flag in (0,1):
   x=features(tr,t,g,flag);key=(flag,a,b)
   if key not in self.h:self.h[key]=[np.eye(len(x))*8,np.zeros(len(x))]
   A,B=self.h[key];A+=np.outer(x,x);B+=x*y
  self.seen[(g,t,a,b)]+=1;self.n+=1
 def seal(self):
  self.W={k:np.linalg.solve(A,B) for k,(A,B) in self.h.items()}
 def choose(self,tr,g,opts,flag):
  xs={t:features(tr,t,g,flag) for t,_,_ in opts};scores=[float(xs[t]@self.W[flag,a,b]) if (flag,a,b) in self.W else 0. for t,a,b in opts]
  j=int(np.argmax(scores));return opts[j],scores[j]

