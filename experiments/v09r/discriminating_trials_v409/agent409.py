"""Standalone NumPy actor for this study's public thermal-task protocol. No environment or evaluator."""
from pathlib import Path
import numpy as np
from history409 import symbol
from learner407 import design,model
from inquiry409 import Bank
class Policy:
 def __init__(self,folder,source,track):
  with np.load(Path(folder)/f'{source}_{track}.npz',allow_pickle=False) as f:
   self.bank=Bank(*[f[n] for n in ('ids','R','X','Y','w')]);self.residual=f['residual'];self.warm=f['warm']
 def slate(self,tr,submitted,g,legal,rng):
  options=[(t,int(a),b) for t,a in enumerate(submitted) if t>=4 for b in range(4) if int(a)!=b and (t!=4 or legal[b])]
  if len(options)<6:return [],[]
  X=design(tr,g,options);omit=int(rng.integers(len(options)));ids=[n for n in range(len(options)) if n!=omit];_,v=model(self.warm,X);base=[]
  for k in (0,1):
   x=max(ids,key=lambda j:v[j,k]);base.append(x);ids.remove(x)
  base+=list(map(int,rng.choice(ids,2,replace=False)));left=[n for n in range(len(options)) if n not in base]
  base+=[left[int(n)] for n in rng.choice(len(left),2,replace=False)]
  return [options[n] for n in base],[options[n] for n in base]+[o for n,o in enumerate(options) if n not in base]
 def begin(self,tr,g,options,mode='learned',random_choice=0):
  corrected={'stable_open':'open_value','stable_six':'six_value','stable_mask':'mask_open','stable_self':'self_open'}
  if mode in corrected:
   from stable409 import StableInquiry
   dec=StableInquiry(self.bank,tr,g,options);key=corrected[mode];return Session(key,dec.ask(random_choice)[key],dec,True)
  if mode in ('open_value','six_value','open_info','six_info','open_uniform','direct3','mask_open','self_open'):
   from open_policy409 import OpenInquiry
   dec=OpenInquiry(self.bank,tr,g,options);q=dec.ask(random_choice)[mode];return Session(mode,q,dec,True)
  case=self.bank.from_public(tr,g,options);q=case.proposals(self.residual,random_choice)[mode];return Session(mode,q,case,False)
class Session:
 def __init__(self,mode,q,law,is_open):
  self.mode=mode;self.q=int(q);self.law=law;self.is_open=is_open
 def after_probe(self,observed):
  self.obs=observed
  if self.is_open:a=self.law.read(self.mode,self.q,observed)
  elif self.mode in ('direct_repeat','mask_receipt'):a=self.law.direct
  else:a,_=self.law.update(self.q,observed)
  self.a=int(a);return self.a
 def after_two_trials(self,first,second):
  return self.a if first[1]+second[1]+(self.obs[1] if self.mode in ('direct3','direct_repeat') else 0)>0 else -1

