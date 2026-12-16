from world448 import ROOT,rd,wr,dig,enc,np,hh,P,EDGE,J,desc,relevant
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
K=16;S=18;D=12;QJ=6*J;A=4; ti=lambda x:torch.as_tensor(x,dtype=torch.long)
def tf(x):return torch.as_tensor(x,dtype=torch.float32)
def soft(x,axis=-1):
 z=np.exp(x-np.max(x,axis=axis,keepdims=True));return z/z.sum(axis=axis,keepdims=True)
def load_data(part,keys):
 o=ROOT/part;chunks=[]
 for z in rd(o/'done.json')['shards']:
  p=o/('batch_%d.npz'%z['i']);assert dig(p)==z['data']
  with np.load(p) as a:chunks.append({k:a[k] for k in keys})
 return {k:np.concatenate([z[k] for z in chunks]) for k in keys}
def fitroot(rt):return np.asarray([hh('fit448:'+str(z))%5!=0 for z in rt])
def prof(Z):
 # Only single-action response patterns enter profile discovery, no task outcomes or terminal signs.
 v=np.concatenate([Z[:,:,q,relevant(q)]//3 for q in EDGE],axis=2)
 return np.concatenate([(v==k).mean(1) for k in (1,2,3,5)],axis=1).astype('f4')
def dist(x,c):return ((x*x).sum(1,keepdims=True)-2*x@c.T+(c*c).sum(1)).clip(0)
def dictionary(d,ok):
 z=d['Z'];l=prof(z[:,::2]);r=prof(z[:,1::2]);v=(l+r)*.5;m=v[ok].mean(0);scale=np.sqrt(v[ok].var(0)+.04**2);a=(l[ok]-m)/scale;b=(r[ok]-m)/scale;C=a.T@b/len(a);eu,U=np.linalg.eigh((C+C.T)*.5);U=U[:,-12:][:,::-1].copy();assert eu[-12]>0
 code=lambda t:(t-m)/scale@U
 pt=code(v);x=pt[ok];rng=np.random.default_rng(448119);c=[x[np.argmin((x*x).sum(1))]];dd=dist(x,np.stack(c)).ravel()
 for i in range(1,K):
  w=x[rng.choice(len(x),p=dd.astype('f8')/dd.sum(dtype='f8'))];c.append(w);dd=np.minimum(dd,dist(x,w[None])[:,0])
 c=np.stack(c)
 for j in range(70):
  ids=dist(x,c).argmin(1);c1=np.stack([x[ids==k].mean(0) if (ids==k).any() else x[dd.argmax()] for k in range(K)])
  if np.allclose(c,c1):break
  c=c1
 idx=dist(pt,c).argmin(1);a0=dist(code(l),c).argmin(1);a1=dist(code(r),c).argmin(1);N=len(z);n=np.bincount(idx[ok],minlength=K);assert n.min()>0
 U0=np.arange(QJ)*S;cnt=np.zeros((K,QJ,S),'f8');zf=z.reshape(N,z.shape[1],QJ)
 for k in range(K):
  zs=zf[(idx==k)&ok];cnt[k]=np.bincount((zs+U0[None,None,:]).ravel(),minlength=QJ*S).reshape(QJ,S)
 marginal=(cnt.sum(0)+.2);marginal/=marginal.sum(-1,keepdims=True);prob=cnt+12*marginal;prob/=prob.sum(-1,keepdims=True)
 val=d['Y'].mean(1);val=val-val.mean(1,keepdims=True);V=np.stack([val[(idx==k)&ok].mean(0) for k in range(K)]);med=[int(np.where(ok)[0][dist(x,c)[:,k].argmin()]) for k in range(K)]
 X=d['X'][ok];di=dict(mx=X.mean(0),sx=np.sqrt(X.var(0)+.03**2),pl=m,scale=scale,projection=U,centers=c,ratio=np.log(prob/marginal[None]).astype('f4'),base=np.log(marginal).astype('f4'),val=V.astype('f4'),count=n,medroot=d['rt'][med],medbranch=d['branch'][med],medrules=d['rules'][med],eigen=eu[-12:][::-1],mean_cost=d['C'][ok].mean((0,1)))
 return di,idx,dict(fit_modes=n,valid_modes=np.bincount(idx[~ok],minlength=K),valid_split_match=float(np.mean(a0[~ok]==a1[~ok])),valid_independent_match=float((np.bincount(a0[~ok],minlength=K)@np.bincount(a1[~ok],minlength=K))/(~ok).sum()**2))
def labels(Z,bank):
 v=(prof(Z[:,::2])+prof(Z[:,1::2]))/2;return dist((v-bank['pl'])/bank['scale']@bank['projection'],bank['centers']).argmin(1)
class Network(nn.Module):
 def __init__(self,bank):
  super().__init__();n=len(bank['mx']);self.h=nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU());self.pr=nn.Linear(64,K);self.out=nn.Linear(64,4);self.by=nn.Linear(64,K*4);self.map=nn.Linear(64,D);self.axes=nn.Parameter(torch.randn(D,QJ,S)*.012);self.cost=nn.Linear(64,6);self.trust=nn.Linear(64,6)
  self.register_buffer('base',tf(bank['base']));self.register_buffer('ratio',tf(bank['ratio']));self.register_buffer('val',tf(bank['val']));self.register_buffer('c0',tf(bank['mean_cost']))
  with torch.no_grad():
   self.pr.bias.copy_(tf(np.log(bank['count']/bank['count'].sum())));nn.init.zeros_(self.by.weight);nn.init.zeros_(self.by.bias);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias);nn.init.zeros_(self.trust.weight);self.trust.bias.fill_(.541325);self.cost.weight.zero_();self.cost.bias.zero_()
 def heads(self,x):
  h=self.h(x);p=self.pr(h).softmax(-1);m=self.out(h)[:,None,:]+self.by(h).reshape(-1,K,A)+self.val;return p,m-m.mean(-1,keepdim=True),self.map(h),self.c0+self.cost(h),F.softplus(self.trust(h))+.00001
 def laws(self,h,ids):
  # [batch,nquestions] -> [batch,nquestions,mode,symbol]
  a=self.axes.permute(1,0,2)[ids];off=torch.einsum('bd,bjds->bjs',h,a)+self.base[ids];return (off[:,:,None,:]+self.ratio.permute(1,0,2)[ids]).log_softmax(-1)
def weights(w,l,beta):
 z=np.log(w.clip(1e-20)) + beta*np.log(l.clip(1e-20));return soft(z)
def priority(v,F0):return F0 if max(v)-v[F0]<1.e-11 else int(np.argmax(v))
class Planner:
 def __init__(self,name):
  p=ROOT/name;lock=rd(p/'lock.json');assert dig(p/'model.pt')==lock['model'] and dig(p/'bank.npz')==lock['bank']
  with np.load(p/'bank.npz') as f:self.B=dict(f)
  self.net=Network(self.B);self.net.load_state_dict(torch.load(p/'model.pt',weights_only=True,map_location='cpu'));self.net.eval()
 @torch.inference_mode()
 def context(self,x,inc):
  b=self.B;p,m,h,cs,bt=self.net.heads(tf((x-b['mx'])/b['sx'])[None]);lg=self.net.base+(h@self.net.axes.flatten(1)).reshape(QJ,S);L=(lg[None]+self.net.ratio).softmax(-1).numpy().astype('f8');w=p[0].numpy().astype('f8');mu=m[0].numpy().astype('f8');cv=cs[0].numpy().clip(1);beta=bt[0].numpy();act=[priority(v,inc) for v in mu];gap=np.asarray([[max(0.,mu[i,act[i]]-mu[i,act[j]])+max(0.,mu[j,act[j]]-mu[j,act[i]]) for j in range(K)] for i in range(K)]);rank=w[:,None]*w[None,:]*gap;mask=np.triu(np.not_equal.outer(act,act),1);rank=np.where(mask,rank,-1);u,v=np.unravel_index(np.argmax(rank),rank.shape);rival=bool(rank[u,v]>0);w=w/w.sum()
  J1=L*w[:,None,None];marg=J1.sum(0);post=soft(np.log(w)[:,None,None]+np.repeat(beta,J)[None,:,None]*np.log(L.clip(1e-30)),axis=0);poster=np.einsum('kjs,ka->jsa',post,mu);choice=poster.argmax(-1);jointval=np.einsum('kjs,ka->jsa',J1,mu);base=(w@mu).max();gain= np.take_along_axis(jointval,choice[:,:,None],axis=2)[:,:,0].sum(1)-base
  pe=L.reshape(K,QJ,6,3).sum(-1);tv=.5*abs(pe[u]-pe[v]).sum(-1);merit=(np.maximum(gain,0.)*(.5+.5*tv))/np.repeat(cv,J);return dict(w=w,mu=mu,L=L,cs=cv,beta=beta,act=act,u=int(u),v=int(v),rival=rival,tv=tv,merit=merit,gain=gain,inc=int(inc))
 def choose(self,H,res,route,rng):
  # Reserve is held out even for ordinary practice. Never pick a question because of its unseen answer.
  inc=H['inc'];mu=H['w']@H['mu'];valid=[q for q in EDGE if q!=res];rank=np.argsort(-mu,kind='stable');ordered=sorted([q for q in range(6) if q!=res],key=lambda q:(-(mu[P[q][0]]+mu[P[q][1]]),q));organic=ordered[0]
  if route=='random':q=int(rng.choice(valid));return q,int(rng.choice(relevant(q)))
  qs=valid if H['rival'] and route=='design' else [organic];ix=np.asarray([q*J+c for q in qs for c in relevant(q)]);j=int(ix[np.lexsort((ix,-H['tv'][ix],-H['merit'][ix]))[0]]);return divmod(j,J)
 def sign(self,H,q,c):
  jj=q*J+c;u,v=H['u'],H['v'];law=H['L'][[u,v],jj];pro=law.reshape(2,6,3).sum(-1);return dict(modes=[u,v],historical_roots=self.B['medroot'][[u,v]],actions=[H['act'][u],H['act'][v]],probabilities=pro,joint=law,w=H['w'],expected=H['w']@H['mu'],dist=float(H['tv'][jj]),rival=H['rival'],value=float(H['gain'][jj]),query=[q,c],fee=float(H['cs'][q]))
 def update(self,H,q,c,s,route='full'):
  L=H['L'][:,q*J+c];like=L[:,s]
  if route=='end_only':like=L.reshape(K,6,3)[:,:,s%3].sum(1)
  elif route=='scramble':like=np.roll(like,1)
  elif route=='ignore':like=np.ones(K)
  w=weights(H['w'],like,H['beta'][q]);nom=priority(w@H['mu'],H['inc']);return w,nom
 def reserve(self,H,w,res):
  return np.einsum('k,kcs->cs',w,H['L'][:,res*J:(res+1)*J]).reshape(J,6,3).sum(-1)

