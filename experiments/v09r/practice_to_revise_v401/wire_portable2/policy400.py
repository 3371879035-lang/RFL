"""Load V400's learned two-decision policy without an optimizer, simulator or torch. The caller supplies observed data, not a root ID."""
from pathlib import Path
import json
import numpy as np
LIVE=35
def oh(a):
 z=np.zeros(4,np.float32)
 if a>=0:z[int(a)]=1
 return z
def prep(x,b,g,l):return np.r_[np.arcsinh(x),oh(b),g==1,g==2,np.asarray(l,'f')].astype('f')
def state(o,prev,first,req,initial):
 if o is None:return np.zeros(LIVE,'f')
 return np.r_[np.arcsinh(o[:9]),oh(o[9]),oh(prev),oh(first),oh(req),np.arcsinh(np.asarray(o[:9])-np.asarray(initial)[:9]),1].astype('f')
def design(x,e,t,own,side,mode):
 clock=np.zeros(9,'f');clock[t-5]=1;z=np.zeros(LIVE,'f')
 return np.r_[x,oh(e),clock,own if mode else z,side-own if mode==2 else z,np.float32(mode>=1),np.float32(mode==2)].astype('f')
def ff(x,p):
 for i,(W,b) in enumerate(p):
  x=x@W.T+b
  if i+1<len(p):x=np.tanh(x)
 return x
class Decision:
 def __init__(self,w,paired):self.w=w;self.paired=paired
 def early(self,x,b,legal,full):
  v=ff(x,self.w['first'])[4*int(full):4*int(full)+4].copy()
  if self.paired and not full:v[b]=0
  v[~np.asarray(legal,bool)]=-np.inf
  return int(b if v[b]>=v.max()-1e-8 else v.argmax())
 def late(self,x):return ff(x,self.w['late'])
 def option(self,y):
  d=y[:4]-y[4];a=int(d.argmax());return a,float(d[a]),float(y[5])
NAMES=('native','ordinary','early','one_late','first_only','open','live','shadow','firstdiv','mask')
class Trained:
 def __init__(self,model,name):
  if name not in NAMES:raise ValueError('The named predecessor needs its own controller: '+name)
  self.model,self.name=model,name
 @classmethod
 def load(cls,folder,alias='retained'):
  folder=Path(folder);c=json.loads((folder/'modes.json').read_bytes());mode,weights=c[alias]
  with np.load(folder/(weights+'.npz')) as z:
   w={k:[(z[k+str(i)+'w'],z[k+str(i)+'b']) for i in range(3)] for k in ('first','late')};paired=bool(z['paired'].item())
  return cls(Decision(w,paired),mode)
 def begin(self,public_pre,default,goal,legal):
  x=prep(np.asarray(public_pre),default,goal,legal);name=self.name;b=int(default);e=b if name in ('native','one_late') else self.model.early(x,b,legal,full=name!='early');return Episode(self.model,name,x,e)
class Episode:
 def __init__(self,model,name,x,e):
  self.model,self.name,self.x,self.first_request=model,name,x,e;self.done=name in ('native','early','first_only')
 @property
 def needs_reference_prefix(self):return self.name in ('shadow','firstdiv','mask') and not self.done
 def next(self,clock,actual,shadow=None):
  """Frame=(public_state_with_ordinary_action, previous_delivered, first_delivered, previous_requested, public_observation_at_first). A terminated shadow's state is None."""
  if self.done:return -1
  mode=0 if self.name=='open' else 2 if self.name in ('shadow','firstdiv') else 1
  own=state(*actual) if mode else np.zeros(LIVE,'f');other=state(*shadow) if mode==2 else np.zeros(LIVE,'f')
  y=self.model.late(design(self.x,self.first_request,clock,own,other,mode));a,now,wait=self.model.option(y)
  if self.name=='firstdiv':
   diff=(actual[0]!=shadow[0] or actual[1]!=shadow[1])
   if not diff:return -1
   self.done=True;return a if now>1e-8 else -1
  if now<=max(0,wait)+1e-8:return -1
  self.done=True;return a

