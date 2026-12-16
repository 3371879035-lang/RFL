from policy401 import *
from cache401 import j,put,P,OLD,utility
import torch,copy,pickle
from torch import nn
from collections import Counter
def dense_table(D,chain):
 X,I,Y,A=D['X'],D['keys'],D['end'],D['lag'];N=len(X);id=np.arange(N);n=I[:,6];bs=I[:,8];ref=I[:,7];g=I[:,4]
 def val(b):return np.where((ref[:,None]&~b)!=0,-1,(((b&~ref[:,None])&g[:,None])!=0).astype(int))
 base=val(bs[:,None])[:,0];ac=val(Y)-base[:,None];nxt=np.r_[np.all(I[:-1,:4]==I[1:,:4],1)&(I[1:,5]==I[:-1,5]+1),False];old=plegacy(X);vals=ac.copy();_,count=np.unique(I[:,5],return_counts=True)
 def back(p,dep=None):
  y=np.zeros(N,int);l=np.full(N,-1,int)
  for tm in range(13,4,-1):
   ids=np.where(I[:,5]==tm)[0];aa=p[ids];ii=ids[aa<4];jj=aa[aa<4];y[ii]=ac[ii,jj];l[ii]=A[ii,jj];ww=ids[(aa==5)&nxt[ids]]
   g1,l1=(y,l) if dep is None else dep;y[ww]=g1[ww+1];ll=l1[ww+1];l[ww]=np.where(ll>=0,1+ll,-1)
  return y,l
 y,lag=back(old)
 for H in reversed(chain.heads[:9]):y,lag=back(H.act(X),(y,lag))
 wait=np.zeros(N,int);lagw=np.full(N,-1,int);ii=np.where(nxt)[0];wait[ii]=y[ii+1];l=lag[ii+1];lagw[ii]=np.where(l>=0,l+1,-1)
 return np.c_[ac,np.zeros(N,int),wait],np.c_[A,np.full(N,-1),lagw],base
def join(d,parts):
 if not parts:return d
 return {k:np.concatenate([d[k]]+[z[k] for z in parts],axis=0) for k in d if k in ('X','keys','end','lag')}
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.f=nn.Sequential(nn.Linear(N,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,11))
 def predict(self,X):
  y=self.f(X);p=y[:,1:6].sigmoid();m=2*y[:,6:11].tanh();return y[:,0],p,m
class Fit:
 def __init__(self,seed,X):
  torch.manual_seed(seed);self.net=Net();self.opt=torch.optim.AdamW(self.net.parameters(),lr=.002);self.rng=np.random.default_rng(seed);self.m=X.mean(0);self.sd=np.maximum(.22,X.std(0));self.steps=0;self.recent=None
 def head(self,c=None):
  return Head(self.m,self.sd,[(l.weight.detach().numpy().copy(),l.bias.detach().numpy().copy()) for l in self.net.f if isinstance(l,nn.Linear)],c)
 def train(self,X,V,A,B,rounds,ordinary=False,bs=72):
  if len(X)==0:return
  X=torch.tensor(((X-self.m)/self.sd).astype('f'));B=torch.tensor(np.asarray(B,'f'));V=torch.tensor(np.asarray(V,'f'));A=torch.tensor(np.asarray(A,'f'));losses=[]
  for it in range(rounds):
   ix=self.rng.integers(0,len(X),bs);base,p,m=self.net.predict(X[ix]);v=V[ix];a=A[ix];b=B[ix];pred=p*m
   if ordinary:
    ok=torch.isfinite(v);okb=torch.isfinite(b);loss=(base[okb]-b[okb]).square().sum()+(base[:,None]+pred-v)[ok].square().sum();loss=loss/max(1,int(ok.sum()+okb.sum()))
   else:
    maskV=torch.isfinite(v);ex=a>=0;loss=(base-b).square().mean()+(pred[maskV]-v[maskV]).square().mean()+.12*nn.functional.binary_cross_entropy(p[maskV],ex.float()[maskV]);mm=ex&maskV
    if mm.any():loss=loss+.3*(m[mm]-v[mm]).square().mean()
   self.opt.zero_grad();loss.backward();self.opt.step();losses.append(float(loss.detach()))
  self.steps+=rounds;self.recent=float(np.mean(losses))
class Residual:
 def __init__(self):self.xx=np.eye(20)*8.;self.xy=np.zeros(20);self.n=0
 def add(self,x,raw,actual):
  ph=calcphi(x,raw)[0];idx=[q for q in range(5) if q!=nominal(x) and np.isfinite(actual[[0,1,2,3,5][q]])]
  if not idx:return
  labs=np.asarray(actual)[[0,1,2,3,5]];pr=np.asarray(raw)[[0,1,2,3,5]];f=ph[idx].astype(float);y=(labs-pr)[idx];self.xx+=f.T@f;self.xy+=f.T@y;self.n+=len(idx)
 def beta(self):return np.linalg.solve(self.xx,self.xy) if self.n else None
class Learning:
 def __init__(self,i,k,C):
  self.i=i;self.k=k;self.C=C;self.seed=C['seed']+i*991+int(k=='T');self.rng=np.random.default_rng(self.seed);self.warm=dict(np.load(P/'archive'/f'{i}_{k}.npz'));self.warm={n:z for n,z in self.warm.items() if n in ('X','keys','end','lag')};self.new=[];self.ord_rows=[];self.inc=Chain();self.res=Residual();self.channel=np.ones((5,5))+2*np.eye(5);self.R=Fit(self.seed,self.warm['X']);g,l,b=dense_table(self.warm,self.inc);self.R.train(self.warm['X'],g[:,[0,1,2,3,5]],l[:,[0,1,2,3,5]],b,C['warm_updates']);self.M=copy.deepcopy(self.R);self.O=copy.deepcopy(self.R);self.freeze0=self.R.head();self.reviewed=0;self.accepted=0;self.receipts=0;self.ordinary_budget=0;self.binding=[0,0];self.refresh()
 def refresh(self):
  D=join(self.warm,self.new);Y,_,_=dense_table(D,self.inc);self.RH=self.R.head(self.res.beta());self.OH=self.O.head();self.MH=self.M.head();self.bank=Bank(self.RH,D['X'],D['keys'],Y,self.channel/self.channel.sum(1)[:,None]);self.X=D['X']
 def add_channel(self,one,two):
  for a in range(6):
   for b in range(a):
    # ordered, because reversing a contrast reverses the observed error
    v=one[a]-one[b];w=two[a]-two[b]
    for s in (-1,1):self.channel[s*v+2,s*w+2]+=1;self.channel[s*w+2,s*v+2]+=1
 def optimize(self):
  C=self.C;D=join(self.warm,self.new);Y,lg,b=dense_table(D,self.inc);c=[0,1,2,3,5];n0=len(self.warm['X']);nn=len(Y)-n0
  # Sample recent real investigations and the archived factual trees at the same rate for the two paired-data learners.
  if nn<=0:return
  n=min(1200,nn);wi=self.rng.integers(0,n0,n);ii=n0+self.rng.integers(0,nn,n);ids=np.r_[wi,ii];self.R.train(D['X'][ids],Y[ids][:,c],lg[ids][:,c],b[ids],C['updates'])
  by={};IX=D['keys'];alln=np.arange(n0,len(Y));perm=np.arange(len(Y))
  for ti in range(5,14):
   for a in range(4):
    ix=alln[(IX[alln,5]==ti)&(IX[alln,6]==a)]
    if len(ix)>1:perm[ix]=np.roll(ix,int(self.rng.integers(1,len(ix))))
  self.binding[0]+=int((IX[ids,1]!=IX[perm[ids],1]).sum());self.binding[1]+=len(ii);q=perm[ids];self.M.train(D['X'][ids],Y[q][:,c],lg[q][:,c],b[q],C['updates'])
  # Ordinary operator receives a true reference for every exercised plan. One terminal does not reveal untried alternatives.
  osel=self.rng.integers(0,len(self.ord_rows),size=max(2*n,80));xx,yy,bb=(np.stack(q) for q in zip(*(self.ord_rows[s] for s in osel)));self.O.train(xx,yy,np.zeros_like(yy),bb,C['updates'],True);self.refresh()
 def proposals(self):
  return dict(original=Chain(),incumbent=self.inc,initial=Chain().child(self.freeze0,'initial'),direct=self.inc.child(self.RH.direct(),'direct'),calibrated=self.inc.child(self.RH,'calibrated'),ordinary=self.inc.child(self.OH,'ordinary'),misbound=self.inc.child(self.MH,'misbound'))
 def save(self,d,tag):
  p=d/(self.k+'_'+tag+'.pkl')
  with p.open('xb') as f:pickle.dump(dict(inc=self.inc,models=self.proposals(),bank=self.bank,R=self.RH,channel=self.channel,stats=dict(steps=[self.R.steps,self.O.steps,self.M.steps],new=len(self.new),rehearsal_credits=self.receipts,ordinary_credits=self.ordinary_budget,calibration_observations=self.res.n,binding=self.binding,review=self.reviewed,adopt=self.accepted)),f,protocol=5)

