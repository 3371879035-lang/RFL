"""Train on mean conditional consequences; no selection on individual lucky outcomes."""
from brain487 import *
def counter(v,opts):
 o=(2,*v['path'][0],30,*EMPTY,*EMPTY)
 # Replay original O history only, with B alone and AB. No simulator transitions.
 b,u=[np.array(divergence(v,qs)) for qs in ([single_b(o,q) for q in opts],opts)]
 t,a=b.T;r,c=u.T
 return np.c_[t>=0,t/256,r>=0,r/256,t==r,a==c,(t>=0)&(t<r),a>=8,c>=8]
def matrix(h,ds,geo):
 v=np.asarray(ds,float);a=np.ravel(h['seq']);g=np.asarray(geo)
 return np.c_[v,g,np.broadcast_to(np.r_[a,h['summary']],(len(v),94)),g[:,:12]*a.reshape(5,18)[-1,:12]]
def learn():
 import torch,copy
 from torch import nn
 from torch.nn import functional as F
 torch.set_num_threads(1);torch.manual_seed(487);rng=np.random.default_rng(487)
 rows=read('supp.json');data=[];conditional=[];transitions=[];labels=[];ids=[];ix=0;pairs=[]
 for j,u in enumerate(rows):
  ctx=context(u['r']);v=roll(ctx,0,incumbent(ctx),receipt=True)
  assert encode(v,v,incumbent(ctx))['seq']==u['h'][0]['seq']
  x=matrix(u['h'][1],u['ds'],np.c_[u['geo'],counter(v,u['opts'])]);y=np.array(u['y']);n=len(x)
  assert len(y)==16
  # AB,A,B, re-entry into A's terminal danger, strict, expected failed duration, conditional delta
  ab=y[:,:,3];fail=1-ab;d=(ab-y[:,:,1]).mean(0)
  outcome=np.c_[y[:,:,[3,1,2,9,6]].mean(0),(fail*y[:,:,8]/256).mean(0),d,y[:,:,[4,10,11,12,13,14]].mean(0)]
  transitions.append(np.stack([((1-y[:,:,1])*ab).sum(0),((1-ab)*y[:,:,1]).sum(0),(1-y[:,:,1]).sum(0),y[:,:,1].sum(0)],1))
  conditional.append((y[:,:,13]*ab).mean(0))
  ids.extend([j]*n);data.append(x);labels.append(outcome)
  for i in np.flatnonzero(d>d.min()):
   lower=np.flatnonzero(d<d[i])
   for z in rng.choice(lower,min(len(lower),6),replace=False):pairs.append((ix+i,ix+z,j))
  ix+=n
 ids=np.array(ids);train=ids<256;x=np.concatenate(data);y=np.concatenate(labels)
 center=x[train].mean(0);sd=x[train].std(0).clip(.08);X=torch.tensor(((x-center)/sd).clip(-4,4),dtype=torch.float);Y=torch.tensor(y,dtype=torch.float)
 class Model(nn.Module):
  def __init__(self):
   super().__init__();self.l=nn.Linear(X.shape[1],48);self.o=nn.Linear(48,11)
  def forward(self,v):return self.o(self.l(v).tanh())
 model=Model();nets=[model,copy.deepcopy(model)];opts=[torch.optim.AdamW(m.parameters(),lr=.0015) for m in nets]
 bag=np.asarray([a[:2] for a in pairs if a[2]<256]);ts=np.flatnonzero(train)
 for step in range(1100):
  pos,neg=bag[rng.integers(len(bag),size=96)].T
  rand=rng.choice(ts,192);k=np.r_[pos,neg,rand]
  for j,(model,opt) in enumerate(zip(nets,opts)):
   f=model(X[k]);t=Y[k];loss=F.binary_cross_entropy_with_logits(f[:,:5],t[:,:5])
   loss+=((1-t[:,0])*f[:,5].sigmoid()-t[:,5]).square().mean()
   loss+=F.binary_cross_entropy_with_logits(f[:,7:11],t[:,7:11])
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
  # Logistic marginal recalibration and conditional joint (not independent product).
  def logfit(L,t):
   def obj(w):
    v=L@w
    return (np.logaddexp(0,v)-t*v).sum()+w[1:]@w[1:],L.T@(sig(v)-t)+np.r_[0,2*w[1:]]
   return minimize(obj,np.zeros(L.shape[1]),method='L-BFGS-B',jac=True).x
  U=Z[hold];A=np.array([logfit(np.c_[np.ones(len(U)),U[:,k]],y[hold,k]) for k in range(7,11)])
  # Detached r, m and gain | actual action divergence. Equal data; no loss enters the four-factor trunk.
  F=np.c_[np.ones(len(Z)),Z]
  def conditional_fit(target,mass):
   R=F[train];Y=target[train];N=mass[train]
   def obj(w):
    v=R@w
    return np.sum(N*np.logaddexp(0,v)-Y*v)+2*w[1:]@w[1:],R.T@(N*sig(v)-Y)+np.r_[0.,4*w[1:]]
   return minimize(obj,np.zeros(R.shape[1]),jac=True,method='L-BFGS-B').x
  wins=np.concatenate(conditional)
  # AB == A if actions never diverge: E[AB-A] = P(act) E[AB-A|act].
  prior=np.array([conditional_fit(y[:,11],np.ones(len(y))),conditional_fit(y[:,12],y[:,11]),conditional_fit(wins,y[:,11]),conditional_fit(wins-y[:,6],y[:,11])])
  S=factors(U,A)
  J=logfit(S,y[hold,4])
  L=np.c_[combine(U,raw,role),S[:,1:]];t=y[hold,0]
  def obj(w):
   r=L@w
   return (np.logaddexp(0,r)-r*t).sum()+w[1:]@w[1:]
  w=minimize(obj,np.zeros(L.shape[1]),method='BFGS').x
  Fd=np.c_[np.ones(len(t)),sig(Z[hold,5]),duration];v=np.linalg.solve(Fd.T@((1-t)[:,None]*Fd)+np.diag([.01,1,1]),Fd.T@y[hold,5])
  # Held-out paired calibration: the two transitions condition on parent outcome.
  D0=np.c_[np.ones(len(U)),U[:,[0,1,2,6]],L@w,S[:,1:5]]
  T=np.concatenate(transitions)[hold]
  tc=fit_transitions(D0,T)
  out[role]=dict(tc=tc.tolist(),counts=T.sum(0).tolist(),prior=prior.tolist(),A=A.tolist(),J=J.tolist(),frequency=y[train][:,[7,8,9,10,4]].mean(0).tolist(),center=center.tolist(),sd=sd.tolist(),w=w.tolist(),v=v.tolist(),pairs=len(bag),validation=len(pairs)-len(bag),updates=1100,**{k:v.detach().numpy().tolist() for k,v in m.state_dict().items()})
 put('retrieval.json',out)
def factors(z,A):
 p=sig(z[:,7:11]*A[:,1]+A[:,0])
 return np.c_[np.ones(len(p)),p,z[:,4],p.prod(1),p[:,1]*p[:,2],p[:,1]*p[:,3]]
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
 S=factors(z,m['A']);joint=np.minimum(sig(S@m['J']),S[:,1:5].min(1))
 R=sig(np.c_[np.ones(len(z)),z]@m['prior'].T)
 log=np.c_[combine(z,p,role),S[:,1:]]@m['w']
 tr=sig(np.c_[np.ones(len(z)),z[:,[0,1,2,6]],log,S[:,1:5]]@m['tc'].T)
 return tr,np.c_[S[:,1:5],joint],sig(log),np.clip(np.c_[np.ones(len(z)),sig(z[:,5]),d]@m['v'],2/256,1),np.c_[R[:,:2],R[:,2]-R[:,3]]
if __name__=='__main__':learn()
