"""NumPy only. Failure editing, initial root generation, and all interventions are performed by the external environment."""
from pathlib import Path
import numpy as np
from decision408 import Case,other,keep
from learner407 import design,model,question
class Policy:
 def __init__(self,folder,source,track):
  with np.load(Path(folder)/f'{source}_{track}.npz',allow_pickle=False) as f:
   for key in f.files:setattr(self,key,f[key])
 def prepare(self,sixteen_real_roots):
  ids={int(h):i for i,h in enumerate(self.history)};idx=[ids[int(h)] for h in sixteen_real_roots]
  if len(set(idx))!=16 or len(idx)!=16:raise ValueError('This trained protocol uses 16 different real prior roots.')
  x=self.X[idx];y=self.Y[idx];return self.warm+self.P@x.T@np.linalg.solve(np.eye(16)+x@self.P@x.T,y-x@self.warm)
 def slate(self,path,submitted,goal,legal,rng):
  edits=[(t,int(a),b) for t,a in enumerate(submitted) if t>=4 for b in range(4) if b!=a and (t!=4 or legal[b])]
  if len(edits)<5:return []
  x=design(path,goal,edits);excluded=int(rng.integers(len(edits)));rem=[i for i in range(len(edits)) if i!=excluded];_,v=model(self.warm,x);chosen=[]
  for h in (0,1):
   j=max(rem,key=lambda i:v[i,h]);chosen.append(j);rem.remove(j)
  chosen+=list(map(int,rng.choice(rem,2,replace=False)))
  return [edits[i] for i in chosen]
 def begin_failure(self,W,ordinary_path,goal,four_edits,process=True):
  x=design(ordinary_path,goal,four_edits);p,v=model(W,x)
  # Exclude nothing from the four: the earlier V407 withheld fifth item was never a legal query.
  mean=p.mean(1);q=int(np.argmax((p*np.log(p/mean[:,None,:])).sum(axis=(1,2))*.5));tag='full' if process else 'end'
  return Session(Case(x,p,v,four_edits,q),getattr(self,tag+'_read'),getattr(self,tag+'_route'),process)
class Session:
 def __init__(self,case,read,router,process):
  self.case=case;self.q=case.q;self.r=read;self.router=router;self.full=process;self.H=[]
 def scores(self):return self.case.v[:,1]+self.case.phi(self.H,self.full)@self.r
 def after_diagnostic(self,actual):
  self.H=[(self.q,actual)];self.s0=self.scores();self.a=int(np.argmax(self.s0));return self.a
 def after_first_whole(self,actual):
  self.H.append((self.a,actual));s=self.scores();alternative=other(s,self.a)
  x=self.case.dphi(self.H[0][1],self.a,actual,alternative,self.s0,s,self.full);self.repeat_minus_switch=float(x@self.router)
  self.b=self.a if self.repeat_minus_switch>=0 else alternative;return self.b
 def after_second_whole(self,actual):
  self.H.append((self.b,actual));return keep(self.scores(),[self.a,self.b]) # -1 means retain ordinary program B

