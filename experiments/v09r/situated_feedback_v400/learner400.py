"""Conditional two-opportunity policy; tensors contain public observations only."""
import numpy as np,torch,copy
from torch import nn
E4=np.eye(4,dtype='f');T9=np.eye(9,dtype='f')
def oh(a):return E4[int(a)] if a>=0 else np.zeros(4,'f')
def prep(x,b,g,allowed):return np.r_[np.arcsinh(x),oh(b),g==1,g==2,np.asarray(allowed,'f')].astype('f')
F0=83;LIVE=35;CORE=F0+4+9;TOTAL=CORE+2*LIVE+2
def state(o,prev,first,last_requested,initial):
 if o is None:return np.zeros(LIVE,'f')
 return np.r_[np.arcsinh(o[:9]),oh(o[9]),oh(prev),oh(first),oh(last_requested),np.arcsinh(np.array(o[:9])-initial[:9]),1].astype('f')
def design(x,e,t,own,shadow,mode):
 h=[x,oh(e),T9[t-5]];zero=np.zeros(LIVE,'f');return np.concatenate([*h,own if mode else zero,(shadow-own) if mode==2 else zero,np.array([mode>=1,mode==2],dtype='f')]).astype('f')
def inputs(x,e,t,own,shadow):return np.stack([design(x,e,t,own,shadow,m) for m in range(3)])
class Model(nn.Module):
 def __init__(self):
  super().__init__()
  def mlp(n,m):
   a=nn.Sequential(nn.Linear(n,72),nn.Tanh(),nn.Linear(72,40),nn.Tanh(),nn.Linear(40,m));nn.init.zeros_(a[-1].weight);nn.init.zeros_(a[-1].bias);return a
  self.first=mlp(F0,16);self.late=mlp(TOTAL,6)
def pack(net):
 return {name:[(r.weight.detach().numpy().copy(),r.bias.detach().numpy().copy()) for r in getattr(net,name) if isinstance(r,nn.Linear)] for name in ('first','late')}
def fw(p,x):
 for i,(w,b) in enumerate(p):
  x=x@w.T+b
  if i<len(p)-1:x=np.tanh(x)
 return x
class Decision:
 def __init__(self,w,paired=True):self.w=w;self.paired=paired
 def first_values(self,x,b):
  v=fw(self.w['first'],x)[:8].reshape(2,4).copy()
  if self.paired:v[0,b]=0.
  return v
 def early(self,x,b,legal,full=True):
  values=self.first_values(x,b)[int(full)].copy();values[~np.asarray(legal,bool)]=-np.inf;return int(b if values[b]>=np.max(values)-1e-8 else values.argmax())
 def late(self,z):return fw(self.w['late'],z)
 @staticmethod
 def option(y,nom=None):
  gain=y[:4]-y[4];a=int(np.argmax(gain));return a,float(gain[a]),float(y[5])
 def fired(self,y):a,est,wait=self.option(y);return a if est>max(0,wait)+1e-8 else -1
class Learner:
 def __init__(self,seed,paired):
  torch.manual_seed(seed);self.net=Model();self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0018);self.rng=np.random.default_rng(seed);self.paired=paired;self.er=[];self.lr=[];self.rounds=0;self.policy=Decision(pack(self.net),paired);self.error=np.array([1.,1.]);self.eno=2.
 def early_row(self,x,a,first,full):
  y=np.full(16,np.nan,'f');y[a]=first;y[a+4]=full;self.er.append((x,y))
 def factual(self,x,a,end):
  y=np.full(16,np.nan,'f');y[8+2*a:10+2*a]=[bool(end&1),bool(end&2)];self.er.append((x,y))
 def late_row(self,z,y):self.lr.append((np.asarray(z,'f'),np.asarray(y,'f')))
 def fit(self,rounds,bs):
  loss=[];self.net.train()
  for j in range(rounds):
   obj=[]
   for records,f in [(self.er,self.net.first),(self.lr,self.net.late)]:
    if not records:continue
    ix=self.rng.integers(0,len(records),bs);X,Y=(torch.from_numpy(np.stack(z)) for z in zip(*(records[n] for n in ix)));v=f(X);mask=torch.isfinite(Y);obj.append((v[mask]-Y[mask]).square().mean())
   if obj:
    v=sum(obj);self.opt.zero_grad();v.backward();self.opt.step();loss.append(float(v.detach()))
  self.rounds+=len(loss);self.policy=Decision(pack(self.net),self.paired);return dict(steps=len(loss),objective=float(np.mean(loss)) if loss else None,early=len(self.er),late=len(self.lr))
 def evidence(self,measured,oldpair):
  # Likelihoods based on actual past out-of-sample squared prediction errors. No terminal of the withheld repair is consulted.
  var=np.maximum(.005,self.error/self.eno);q=-.5*(measured-np.asarray(oldpair))**2/var-.5*np.log(var);w=np.exp(q-q.max());return w/w.sum()
 def update_error(self,obs,pr):self.error+=(obs-np.asarray(pr))**2;self.eno+=1
 def save(self):return dict(net=self.net.state_dict(),opt=self.opt.state_dict(),early=self.er,late=self.lr,rounds=self.rounds,rng=self.rng.bit_generator.state,paired=self.paired,error=self.error,eno=self.eno)
 @classmethod
 def resume(cls,z):
  o=cls(0,z['paired']);o.net.load_state_dict(z['net']);o.opt.load_state_dict(z['opt']);o.er=z['early'];o.lr=z['late'];o.rounds=z['rounds'];o.rng.bit_generator.state=z['rng'];o.error=z['error'];o.eno=z['eno'];o.policy=Decision(pack(o.net),o.paired);return o
def flat(p):return dict(paired=p.paired,weights=p.w)
def restore(p):return Decision(p['weights'],p['paired'])
