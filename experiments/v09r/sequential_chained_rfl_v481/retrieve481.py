"""Train on mean conditional consequences; no selection on individual lucky outcomes."""
from brain481 import *
def matrix(h,ds,geo):
 v=np.asarray(ds,float);a=np.ravel(h['seq']);g=np.asarray(geo)
 return np.c_[v,g,np.broadcast_to(np.r_[a,h['summary']],(len(v),94)),g[:,:12]*a.reshape(5,18)[-1,:12]]
def learn():
 import torch,copy
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.manual_seed(481);rng=np.random.default_rng(481)
 rows=read('supp.json');data=[];labels=[];ids=[];ix=0;pairs=[]
 for j,u in enumerate(rows):
  x=matrix(u['h'][1],u['ds'],u['geo']);y=np.array(u['y']);n=len(x)
  assert len(y)==16
  # AB,A,B, re-entry into A's terminal danger, strict, expected failed duration, conditional delta
  ab=y[:,:,3];fail=1-ab;d=(ab-y[:,:,1]).mean(0)
  outcome=np.c_[y[:,:,[3,1,2,9,6]].mean(0),(fail*y[:,:,8]/256).mean(0),d]
  ids.extend([j]*n);data.append(x);labels.append(outcome)
  for i in np.flatnonzero(d>d.min()):
   lower=np.flatnonzero(d<d[i])
   for z in rng.choice(lower,min(len(lower),6),replace=False):pairs.append((ix+i,ix+z,j))
  ix+=n
 ids=np.array(ids);train=ids<256;x=np.concatenate(data);y=np.concatenate(labels)
 center=x[train].mean(0);sd=x[train].std(0).clip(.08);X=torch.tensor(((x-center)/sd).clip(-4,4),dtype=torch.float);Y=torch.tensor(y,dtype=torch.float)
 class Model(nn.Module):
  def __init__(self):
   super().__init__();self.l=nn.Linear(X.shape[1],48);self.o=nn.Linear(48,7)
  def forward(self,v):return self.o(self.l(v).tanh())
 model=Model();nets=[model,copy.deepcopy(model)];opts=[torch.optim.AdamW(m.parameters(),lr=.0015) for m in nets]
 bag=np.asarray([a[:2] for a in pairs if a[2]<256]);ts=np.flatnonzero(train)
 for step in range(1100):
  pos,neg=bag[rng.integers(len(bag),size=96)].T
  rand=rng.choice(ts,192);k=np.r_[pos,neg,rand]
  for j,(model,opt) in enumerate(zip(nets,opts)):
   f=model(X[k]);t=Y[k];loss=F.binary_cross_entropy_with_logits(f[:,:5],t[:,:5])
   loss+=((1-t[:,0])*f[:,5].sigmoid()-t[:,5]).square().mean()
   if j==0:
    delta=f[:,6].tanh()
    loss+=(delta-t[:,6]).square().mean()
    # proper soft paired margins, using all 16 tapes of the same root
    target=(1+t[:96,6]-t[96:192,6])/2
    loss+=F.binary_cross_entropy_with_logits(f[:96,6]-f[96:192,6],target)
   else:loss+=F.binary_cross_entropy_with_logits(f[:,6],t[:,0])
   opt.zero_grad();loss.backward();opt.step()
 from scipy.optimize import minimize
 out={}
 for role,m in zip(roles,nets):
  Z=m(X).detach().numpy();hold=~train
  # Map conditional prediction and backbone onto one probability scale on 64 independent contexts
  raw=[];duration=[]
  for u in rows[256:]:
   z=predict(role,u['h'],[u['parent']]+u['ds'],0)
   raw.extend(z['prob'][1:,2]);duration.extend(z['dur'][1:])
  L=combine(Z[hold],raw,role);t=y[hold,0]
  def obj(w):
   r=L@w
   return (np.logaddexp(0,r)-r*t).sum()+w[1:]@w[1:]
  w=minimize(obj,np.zeros(L.shape[1]),method='BFGS').x
  Fd=np.c_[np.ones(len(t)),sig(Z[hold,5]),duration];v=np.linalg.solve(Fd.T@((1-t)[:,None]*Fd)+np.diag([.01,1,1]),Fd.T@y[hold,5])
  out[role]=dict(center=center.tolist(),sd=sd.tolist(),w=w.tolist(),v=v.tolist(),pairs=len(bag),validation=len(pairs)-len(bag),updates=1100,**{k:v.detach().numpy().tolist() for k,v in m.state_dict().items()})
 put('retrieval.json',out)
def combine(z,raw,role):
 p=np.array(raw).clip(.001,.999)
 a=(sig(z[:,1])+np.tanh(z[:,6])).clip(0,1) if role in ('rfl','ablate') else sig(z[:,6])
 return np.c_[np.ones(len(z)),z[:,:5],a,np.log(p/(1-p))]
@functools.lru_cache(None)
def load(role):return {k:np.array(v) for k,v in read('retrieval.json')[role].items()}
def score(role,h,ds,geo,p,d):
 m=load('rfl' if role in ('rfl','ablate') else 'ordinary');a=matrix(h,ds,geo)
 v=np.tanh(((a-m['center'])/m['sd']).clip(-4,4)@m['l.weight'].T+m['l.bias'])
 z=v@m['o.weight'].T+m['o.bias']
 return sig(combine(z,p,role)@m['w']),np.clip(np.c_[np.ones(len(z)),sig(z[:,5]),d]@m['v'],2/256,1)
if __name__=='__main__':learn()