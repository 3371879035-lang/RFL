"""Matched-history ranking and exclusion of repeated terminal traps."""
from brain480 import *
def matrix(h,ds,geo):
 v=np.asarray(ds,float);a=np.ravel(h['seq']);g=np.asarray(geo)
 return np.c_[v,g,np.broadcast_to(np.r_[a,h['summary']],(len(v),94)),g[:,:12]*a.reshape(5,18)[-1,:12]]
def learn():
 import torch,copy
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.manual_seed(480);rng=np.random.default_rng(480)
 rows=read('supp.json');data=[];labels=[];ids=[];ix=0;pairs=[]
 for j,u in enumerate(rows):
  x=matrix(u['h'][1],u['ds'],u['geo']);y=np.array(u['y']);n=len(x)
  outcome=np.c_[y[:,:,3].mean(0),y[:,:,7].mean(0),y[:,:,6].mean(0),y[:,:,5].mean(0)]
  ids.extend([j]*n);data.append(x);labels.append(outcome)
  for z in y:
   positive=np.flatnonzero(z[:,3]);negative=np.flatnonzero(1-z[:,3])
   if not len(negative) or not len(positive):continue
   hard=np.flatnonzero(z[:,7])
   for i in positive:
    for bag in [negative,hard]:
     if len(bag):pairs.append((ix+i,ix+rng.choice(bag),j))
  ix+=n
 ids=np.array(ids);train=ids<256;x=np.concatenate(data);y=np.concatenate(labels)
 center=x[train].mean(0);sd=x[train].std(0).clip(.08);X=torch.tensor(((x-center)/sd).clip(-4,4),dtype=torch.float);Y=torch.tensor(y,dtype=torch.float)
 class Model(nn.Module):
  def __init__(self):
   super().__init__();self.l=nn.Linear(X.shape[1],40);self.o=nn.Linear(40,5)
  def forward(self,v):return self.o(self.l(v).tanh())
 model=Model();nets=[model,copy.deepcopy(model)];opts=[torch.optim.AdamW(m.parameters(),lr=.0015) for m in nets]
 bag=np.asarray([a[:2] for a in pairs if a[2]<256]);ts=np.flatnonzero(train)
 for step in range(900):
  pos,neg=bag[rng.integers(len(bag),size=96)].T
  rand=rng.choice(ts,128);k=np.r_[pos,neg,rand]
  for j,(model,opt) in enumerate(zip(nets,opts)):
   f=model(X[k]);t=Y[k];loss=F.binary_cross_entropy_with_logits(f[:,:4],t)
   if j==0:loss+=F.softplus(f[96:192,4]-f[:96,4]).mean()
   else:loss+=F.binary_cross_entropy_with_logits(f[:192,4],t[:192,0])
   opt.zero_grad();loss.backward();opt.step()
 from scipy.optimize import minimize
 out={}
 for role,m in zip(roles,nets):
  Z=m(X).detach().numpy();hold=~train
  # conditional rank learned on disjoint contexts; convert back to expected probability with held-out intercept
  pp=np.array([a[:2] for a in pairs if a[2]>=256])
  d=Z[pp[:,0]]-Z[pp[:,1]]
  def obj(w):
   r=Z[hold]@w[:5]+w[5];t=y[hold,0];pen=2*w[:5]@w[:5];s=(np.logaddexp(0,r)-r*t).sum()
   return s+pen+(np.logaddexp(0,-d@w[:5]).sum() if role=='rfl' else 0)
  w=minimize(obj,np.zeros(6),method='BFGS').x
  out[role]=dict(center=center.tolist(),sd=sd.tolist(),w=w.tolist(),pairs=len(bag),validation=len(pp),updates=900,**{k:v.detach().numpy().tolist() for k,v in m.state_dict().items()})
 put('retrieval.json',out)
@functools.lru_cache(None)
def load(role):return {k:np.array(v) for k,v in read('retrieval.json')[role].items()}
def score(role,h,ds,geo):
 m=load('rfl' if role in ('rfl','ablate') else 'ordinary');a=matrix(h,ds,geo)
 v=np.tanh(((a-m['center'])/m['sd']).clip(-4,4)@m['l.weight'].T+m['l.bias'])
 z=v@m['o.weight'].T+m['o.bias']
 return sig(z@m['w'][:5]+m['w'][5])
if __name__=='__main__':learn()
