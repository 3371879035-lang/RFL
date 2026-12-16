"""No simulator, reference labels or future scores available to the deployment decision."""
import numpy as np
def empirical(a,u1,b,u2):
 if a==b:return a if u1+u2>0 else -1
 return max([(0,-1),(u1,a),(u2,b)],key=lambda m:m[0])[1]
def phi(g,opts,q,o0,a,o1,b,o2,score,M,E):
 o=np.array(opts);v=lambda j:float(score[j]) if j>=0 else 0.
 def ae(j):
  if j<0:return 0.
  vals=[obs[1] for n,obs in ((a,o1),(b,o2)) if n==j];return sum(vals)/len(vals)
 val=np.array([v(M),v(E),v(M)-v(E),v(a),v(b),ae(M),ae(E),ae(M)-ae(E)])
 ctx=np.r_[1.,g!=1,a==b,a==q,b==q,M<0,E<0,M==a,E==a,M==b,E==b,o[a,0]/16,o[b,0]/16,(o[a,0]-o[b,0])/16,o[a,1:]==o[b,1:]]
 fact=lambda s:np.r_[np.eye(4)[s[0]],s[1],s[2]]
 return np.r_[ctx,val,np.tanh(4*val),fact(o0),fact(o1),fact(o2),fact(o2)*(a==b),fact(o1)*(E<0),fact(o2)*(E<0),abs(o1[1]-o2[1]),o1[1]*o2[1]]
class Gate:
 def __init__(self,w,mean):self.w=w;self.mean=float(mean)
 def select(self,g,opts,q,o0,a,o1,b,o2,scores,M):
  E=empirical(a,o1[1],b,o2[1]);x=phi(g,opts,q,o0,a,o1,b,o2,scores,M,E);adv=float(x@self.w)
  return {'model':M,'empirical':E,'constant':M if self.mean>0 else E,'situated':M if adv>0 else E},adv

