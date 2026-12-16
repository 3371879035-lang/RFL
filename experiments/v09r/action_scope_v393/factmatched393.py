"""Factual, testable rival predictions, an empirical trust memory and copy-on-practice replay. No solver labels."""
from scopes393 import Regions
import numpy as np,torch,copy
from torch import nn
from collections import defaultdict,Counter
EVENTS=('same_end','lost_a_preserved_goal','new_goal_without_loss','timeliness_gained','timeliness_lost','equipment_gained','equipment_lost','net_better','net_worse')
HEAD=('present_marginal','present_paired','remember_marginal','remember_paired')
def tv(x):return torch.tensor(x,dtype=torch.float32)
def lv(x):return torch.tensor(x,dtype=torch.long)
def score(b,z,g):return np.where((b&~z)!=0,-1,((z&~b&g)!=0).astype(int))
def events(b,y,z,g):
 loss=(y&~z)!=0;gain=(z&~y)!=0;delta=score(b,z,g)-score(b,y,g)
 return np.stack(np.broadcast_arrays(z==y,loss,gain&~loss,(z&~y&1)!=0,(y&~z&1)!=0,(z&~y&2)!=0,(y&~z&2)!=0,delta>0,delta<0),axis=-1).astype(np.float32),delta
def sub(z,ix):return {k:a[ix] for k,a in z.items()}
def cat(rows):return {k:np.concatenate([q[k] for q in rows]) for k in rows[0]}
class Net(nn.Module):
 def __init__(self,d,w=64):
  super().__init__();self.body=nn.Sequential(nn.Linear(d,w),nn.Tanh(),nn.Linear(w,w),nn.SiLU());self.head=nn.Linear(w,16+64+256)
 def forward(self,x):
  n=len(x);z=self.head(self.body(x));return z[:,:16],z[:,16:80].reshape(n,4,4,4),z[:,80:].reshape(n,16,4,4)
class Ensemble:
 def __init__(self,z,seed):
  x=self.input(z['x'],z['past']);self.mu=x.mean(0);self.sd=np.sqrt(x.var(0)+.05);self.p=z['x'].shape[1];torch.manual_seed(seed);net=Net(x.shape[1]);self.ms=[net,copy.deepcopy(net)]
 @staticmethod
 def input(x,h):return np.c_[x,h].astype(np.float32)
 def xs(self,x,h):
  y=(self.input(x,h)-self.mu)/self.sd;z=y.copy();z[:,self.p:]=0;return tv(z),tv(y)
 def train(self,old,seed,steps,fresh=None,reference=None):
  # The extra-archive comparator is matched to actually probed action, goal and old command; every label belongs to its real archive root.
  rng=np.random.default_rng(seed);opt=[torch.optim.AdamW(m.parameters(),lr=.0016 if reference is None else .0008,weight_decay=.002) for m in self.ms];X=self.xs(old['x'],old['past']);ref=reference if reference is not None else fresh;matched=Counter();data=[];bd=48
  if ref is not None:
   valid=np.flatnonzero(ref['probe']>=0);pools={};oo=np.arange(len(old['g']))
   for g,b,a in set(zip(ref['g'],ref['base'],ref['probe'])):
    ii=oo[(old['g']==g)&(old['base']==b)&~old['menu'][:,a]]
    if not len(ii):ii=oo[(old['g']==g)&(old['base']==b)]
    if not len(ii):ii=oo[old['g']==g]
    assert len(ii);pools[g,b,a]=ii
   XR=self.xs(ref['x'],ref['past'])
  for j in range(steps):
   idx=rng.integers(len(old['g']),size=bd if ref is not None else 2*bd);zz=sub(old,idx);xsel=[a[idx] for a in X];M=np.ones((len(idx),4),bool)
   if ref is not None:
    ii=rng.choice(valid,size=bd);zz1=sub(ref,ii);aa=zz1['probe'];gi=zz1['g'];base=zz1['base'];rows=np.array([rng.choice(pools[g,b,a]) for g,b,a in zip(gi,base,aa)]);mask=np.zeros((bd,4),bool);mask[np.arange(bd),aa]=True;mask[np.arange(bd),base]=True
    if fresh is None:
     zr=sub(old,rows);matched['matching_old_command']+=int((zr['base']==base).sum());matched['matching_goal']+=int((zr['g']==gi).sum())
     # If old action absent from a marginal stratum, still match two actual labels, never a synthetic pairing.
     mask=np.zeros_like(mask);mask[np.arange(bd),aa]=True;mask[np.arange(bd),zr['base']]=True;xxr=[a[rows] for a in X]
    else:zr=zz1;xxr=[a[ii] for a in XR]
    zz={n:np.concatenate([zz[n],zr[n]]) for n in ('B','base','bits')};xsel=[torch.cat([l,r],0) for l,r in zip(xsel,xxr)];M=np.concatenate((M,mask));matched['new_slots']+=bd
   b=zz['B'].astype(int);y=zz['bits'][np.arange(len(b)),zz['base']].astype(int);assert np.all(y>=0);s=b*4+y;rr,aa=np.where(M);vv=zz['bits'][rr,aa].astype(int);assert np.all(vv>=0);full=lv(s);rr0=lv(rr);a0=lv(aa);z0=lv(vv);Zrel=lv(y[rr]^vv);bi=lv(b[rr]);ce=nn.functional.cross_entropy
   for h,m in enumerate(self.ms):
    q,marg,pair=m(xsel[h]);loss=ce(q,full)+ce(marg[rr0,bi,a0],z0)+ce(pair[rr0,full[rr0],a0],Zrel);opt[h].zero_grad(set_to_none=True);loss.backward();opt[h].step()
    if j in (0,steps-1):data.append([j+1,h,float(loss.detach())])
  return dict(steps=steps,loss=data,matched=matched)
 def state(self):return dict(mu=self.mu,sd=self.sd,p=self.p,nets=[m.state_dict() for m in self.ms])
 def predict(self,x,h,g,base):
  n=len(g);S=np.arange(16);b=S//4;y=S%4;z=np.arange(4);ew=[];dw=[]
  with torch.no_grad():
   for m,xx in zip(self.ms,self.xs(x,h)):
    q,ma,pa=[v.softmax(-1).numpy() for v in m(xx)];condm=ma[:,b,:,:];condp=np.take_along_axis(pa,np.broadcast_to((y[:,None]^z)[None,:,None,:],pa.shape),3)
    for v in (condm,condp):
     pr=(q[:,:,None,None]*v).transpose(0,2,1,3).reshape(n,4,64);ee=np.zeros((n,4,len(EVENTS)),np.float32);dd=np.zeros((n,4),np.float32)
     for goal in np.unique(g):
      tab,dt=events(b[:,None],y[:,None],z[None,:],goal);ok=g==goal;ee[ok]=pr[ok]@tab.reshape(64,-1);dd[ok]=pr[ok]@dt.astype(np.float32).reshape(64)
     ix=np.arange(n);dd[ix,base]=0;ee[ix,base]=0;ee[ix,base,0]=1
     ew.append(ee);dw.append(dd)
  return np.stack(ew,2),np.stack(dw,2)
def make_psi(e,d,g,base):
 n=len(g);return np.concatenate([e.reshape(n,4,-1),d,np.eye(4)[np.broadcast_to(np.arange(4),(n,4))],np.broadcast_to(np.eye(4)[base][:,None,:],(n,4,4)),np.broadcast_to(g[:,None,None],(n,4,1))],2).astype(np.float32)
class Experience:
 def __init__(self,z,net):
  e,d=net.predict(z['x'],z['past'],z['g'],z['base']);Y=score(z['B'][:,None],z['bits'],z['g'][:,None]);diff=Y-Y[np.arange(len(Y)),z['base'],None];ii,aa=np.where(~z['menu']);x=make_psi(e,d,z['g'],z['base'])[ii,aa];self.tree=Regions.fit(x,diff[ii,aa],1);n=len(self.tree.nodes);self.count=np.zeros(n);self.bias=np.zeros((n,4));self.sq=np.zeros((n,4));self.observe(z,e,d,net)
 def observe(self,z,e=None,d=None,net=None):
  if e is None:e,d=net.predict(z['x'],z['past'],z['g'],z['base'])
  ii,aa=np.where(~z['menu']&(z['bits']>=0));g=z['g'][ii];b=z['B'][ii];zo=z['bits'][ii,z['base'][ii]];za=z['bits'][ii,aa];actual,delta=events(b,zo,za,g);assert np.all(zo>=0) and np.all(za>=0);p=make_psi(e,d,z['g'],z['base'])[ii,aa];lf=self.tree.predict(p);err=delta[:,None]-d[ii,aa];sq=((e[ii,aa]-actual[:,None,:])**2).mean(2)
  np.add.at(self.count,lf,1);np.add.at(self.bias,lf,err);np.add.at(self.sq,lf,sq)
 def scores(self,e,d,g,base):
  n=len(g);l=self.tree.predict(make_psi(e,d,g,base).reshape(n*4,-1)).reshape(n,4);count=self.count[l,None];bc=self.bias[l]/(count+8);br=(self.sq[l]+1.6)/(count+8);weights=1/(.02+br);return ((d+bc)*weights).sum(2)/weights.sum(2),l
 def pack(self):return dict(tree=self.tree.nodes,count=self.count,bias=self.bias,sq=self.sq)
def choose(v,menu,base):
 s=np.where(~menu,v,-np.inf);ix=np.arange(len(s));a=s.argmax(1);return np.where(s[ix,a]>0,a,base)
class Plan:
 def __init__(self,net,cal,mode=-1):self.net=net;self.cal=cal;self.mode=mode;self.early=Regions.zero()
 def act(self,e,d,g,base,menu):
  pred,l=self.cal.scores(e,d,g,base) if self.mode<0 else (d[:,:,self.mode],None);return choose(pred,menu,base)
 def early_fit(self,z):
  n=len(z['g']);i=np.arange(n);base=z['base'];g=z['g'].repeat(2);p=self.net.predict(z['xx'].reshape(n*2,-1),z['past'].repeat(2,0),g,base.reshape(-1));a=self.act(*p,g,base.reshape(-1),z['menu'].reshape(-1,4)).reshape(n,2);bits=z['bits'][i[:,None],np.arange(2)[None,:],a];y=score(z['B'][:,None],bits,z['g'][:,None]);u=z['first'];self.early=Regions.fit(z['px'],y[i,1-u]-y[i,u],1)
 def first(self,px,p):
  j=self.early.predict(px);return np.where(np.array([v['mean'] for v in self.early.nodes])[j]>0,1-p,p)
