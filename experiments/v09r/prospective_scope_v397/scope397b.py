from pathlib import Path
import sys,os,json,gzip,math
ROOT=Path(__file__).resolve().parent;PRE=ROOT.parent/'paired_applicability_v396';sys.path.insert(0,str(PRE))
from relative396 import *
ROOT=Path(__file__).resolve().parent;PRE=ROOT.parent/"paired_applicability_v396"
from collections import Counter,defaultdict
import copy
ARMS=('inquire','yoked','practice')
I4=np.eye(4,dtype=np.float32);N=slice(None)
def one(x):return I4[np.asarray(x,int)]
def X(z,b):return np.c_[z['x'],one(b)].astype('f')
def tensor(v):return torch.as_tensor(np.asarray(v),dtype=torch.float32)
def tint(v):return torch.as_tensor(np.asarray(v),dtype=torch.long)
def soft(v):return torch.softmax(v,-1)
def probs(x):return soft(x).detach().numpy()
UT=np.array([[[[uof(B,c^f,g)-uof(B,c,g) for f in range(4)] for B in range(4)] for c in range(4)] for g in range(4)],np.float32)
def initial(i,k):
 xx=[];yy=[];ids=[];d0=PRE/'fork2'/str(i)
 for j in (0,1,2,4,5,6):
  d=d0/f'{j:03}_practice';z=pubz(arr(d/'public_before.npz'),k);b=arr(d/(k+'_before_upstream.npz'))['original_early'];r=js(d/'service.json')[k];xx.extend(X(z,b));yy.extend([a['natural']['bit'] for a in r]);ids.extend(z['ids'].tolist())
 return np.array(xx),np.array(yy),ids
class Ordinary:
 def __init__(self,xx,yy,C,seed):
  torch.manual_seed(seed);self.C=C;self.mu=xx.mean(0);self.sd=xx.std(0)+.17;self.x=list(xx);self.y=list(yy);self.net=nn.Sequential(nn.Linear(xx.shape[1],72),nn.SiLU(),nn.Linear(72,4));self.opt=torch.optim.AdamW(self.net.parameters(),lr=.0018,weight_decay=.003);self.rng=np.random.default_rng(seed)
  self.fit()
 def add(self,x,y):self.x.extend(x);self.y.extend(y)
 def norm(self,x):return (x-self.mu)/self.sd
 def fit(self):
  x=tensor(self.norm(np.array(self.x)));y=tint(self.y);ls=[]
  for j in range(self.C['epochs']):
   ids=self.rng.integers(len(y),size=self.C['batch']);l=F.cross_entropy(self.net(x[ids]),y[ids]);self.opt.zero_grad();l.backward();self.opt.step();ls.append(l.item())
  return float(np.mean(ls))
 def predict(self,x):
  with torch.no_grad():return probs(self.net(tensor(self.norm(x))))
class Facts(nn.Module):
 def __init__(self,n):
  super().__init__();self.enc=nn.Sequential(nn.Linear(n,80),nn.SiLU(),nn.Linear(80,36),nn.SiLU());self.act=nn.Sequential(nn.Linear(40,36),nn.SiLU());self.read=nn.Linear(36,4*4*2*4);self.ref=nn.Linear(36,4*4);self.acquired=nn.Linear(36,4);self.direct=nn.Linear(36,2);nn.init.zeros_(self.direct.bias)
 def forward(self,x):
  h=self.enc(x);N=len(x);a=torch.eye(4).expand(N,4,4);e=self.act(torch.cat([h[:,None].expand(-1,4,-1),a],-1));return self.read(e).reshape(N,4,4,4,2,4),self.ref(h).reshape(N,4,4),self.acquired(e),self.direct(e),e
def partsvec(table,b,a):return np.stack((table[N,a,0],table[N,b,1],table[N,a,1]),axis=-1) if np.isscalar(b) else np.stack((table[np.arange(len(b)),a,0],table[np.arange(len(b)),b,1],table[np.arange(len(b)),a,1]),axis=-1)
def get3(mat,h,b,v):return np.array([mat[h,v,0],mat[h,b,1],mat[h,v,1]])
def action(val,z,b):
 ii=np.arange(len(b));v=np.where(z['legal'][:,:,None],val,-np.inf).reshape(len(b),8);a=v.argmax(1);n=2*b;return np.where(~z['reach']|(v[ii,n]>=v[ii,a]),n,a).astype(int)
def dy(B,c,y,g):return uof(B,y,g)-uof(B,c,g)
def gateinputs(cs,ws,gdiff,es,known,emb0,emb1):
 # All witness features are pre-terminal. All responses on the right hand side belong to the already tried source.
 size=len(ws);err=np.broadcast_to(es,(size,3));d=emb1-emb0
 return np.c_[ws,np.broadcast_to(cs,(size,3)),err,ws-cs,known,np.mean(d*d,axis=1),np.mean(abs(d),axis=1),gdiff,np.ones(size)].astype(np.float32)
class Agent:
 def __init__(self,bg,C,seed):
  self.C=C;self.mu=bg.mu.copy();self.sd=bg.sd.copy();self.rng=np.random.default_rng(seed);torch.manual_seed(seed);self.net=Facts(len(self.mu));self.gate=nn.Sequential(nn.Linear(17,32),nn.SiLU(),nn.Linear(32,3),nn.Tanh());nn.init.zeros_(self.gate[-2].weight);nn.init.zeros_(self.gate[-2].bias);self.opt=torch.optim.AdamW(self.net.parameters(),lr=.002,weight_decay=.001);self.go=torch.optim.AdamW(self.gate.parameters(),lr=.002);self.rows=[];self.pre=[];self.mem=[];self.gen=0;self.gb=np.zeros((2,2));self.bind=np.zeros((4,4,2,4));self.prior_ref=np.zeros((4,4));self.marg=np.zeros(4);self.fit_n=0
 def compress(self):
  return dict(net=copy.deepcopy(self.net.state_dict()),gate=copy.deepcopy(self.gate.state_dict()),gb=self.gb.copy(),mem=copy.deepcopy(self.mem),bind=self.bind.copy(),ref=self.prior_ref.copy(),mu=self.mu.copy(),sd=self.sd.copy(),gen=self.gen)
 @classmethod
 def restore(cls,d,bag,C):
  q=object.__new__(cls);q.C=C;q.net=Facts(len(d['mu']));q.net.load_state_dict(d['net']);q.gate=nn.Sequential(nn.Linear(17,32),nn.SiLU(),nn.Linear(32,3),nn.Tanh());q.gate.load_state_dict(d['gate']);q.gb=d['gb'];q.mem=d['mem'];q.bind=d['bind'];q.prior_ref=d['ref'];q.mu=d['mu'];q.sd=d['sd'];q.gen=d['gen'];return q
 def store(self,row):self.rows.append(row)
 def fit(self,j):
  self.gen=j;self.mem=[];self.fit_n=len(self.rows)
  if not self.rows:return dict(n=0)
  xx,aa,bb,g,c,b,yn,yl,yr,root=zip(*self.rows);x=tensor((np.array(xx)-self.mu)/self.sd);aa,bb,g,c,b,yn,yl,yr=map(lambda v:np.asarray(v,int),(aa,bb,g,c,b,yn,yl,yr));nr=len(aa);ls=[];ct=np.ones((4,4,2,4))*.5;rf=np.ones((4,4))*.5;np.add.at(rf,(c,b),1)
  for mode,tt in [(0,yn),(1,yr),(1,yl)]:np.add.at(ct,(c,b,mode,tt^c),1)
  self.bind=np.log(ct/ct.sum(-1,keepdims=True));self.prior_ref=np.log(rf/rf.sum(-1,keepdims=True));pr=tensor(self.bind);pb=tensor(self.prior_ref)
  ys=np.stack([[dy(B,C,t,G) for t in (n,l,r)] for B,C,G,n,l,r in zip(b,c,g,yn,yl,yr)])
  # Same paid root yields all three response targets; one loss per bought root, not three independent trials.
  self.gb=np.array([[0,ys[:,1].sum()/(nr+1)],[ys[:,0].sum()/(nr+1),ys[:,2].sum()/(nr+1)]])
  for _ in range(self.C['epochs']):
   ids=self.rng.integers(nr,size=self.C['batch']);rr,rf,m,dd,e=self.net(x[ids]);I=torch.arange(len(ids));V=tint(aa[ids]);D=tint(bb[ids]);Z=tint(c[ids]);B0=tint(b[ids]);l=F.cross_entropy(rf[I,Z]+pb[Z],B0)+F.cross_entropy(m[I,V],Z)
   tt=[(V,0,yn),(D,1,yl),(V,1,yr)]
   for t,(v,s,f) in enumerate(tt):
    l=l+(F.cross_entropy(rr[I,v,Z,B0,s]+pr[Z,B0,s],tint(f[ids]^c[ids]))+F.mse_loss(dd[I,v,s],tensor(ys[ids,t])))/3
   self.opt.zero_grad();l.backward();self.opt.step();ls.append(l.item())
  gl=[]
  if self.pre:
   xx,er,base,y=zip(*self.pre);gp=tensor(np.array(xx));err=tensor(np.array(er));bv=tensor(np.array(base));y=tensor(np.array(y))
   for _ in range(self.C['gate_epochs']):
    ix=self.rng.integers(len(gp),size=self.C['batch']);k=self.gate(gp[ix]);l=F.mse_loss(bv[ix]+k*err[ix],y[ix]);self.go.zero_grad();l.backward();self.go.step();gl.append(l.item())
  return dict(n=nr,transport_examples=len(self.pre),loss=float(np.mean(ls)),gate_loss=float(np.mean(gl)) if gl else None)
 def forward(self,x,b,g,pop):
  with torch.no_grad():raw,rf,q,di,z=self.net(tensor((x-self.mu)/self.sd));p=probs(raw+tensor(self.bind)[None,None]);ref=probs(rf+tensor(self.prior_ref));p=p*ref[:,None,:,:,None,None];yy=UT[g][:,None,:,: ,None,:];delta=(p*yy).sum((3,5));win=(p*(yy>0)).sum((3,5));pq=probs(q);direct=di.numpy();emb=z.numpy()
  ii=np.arange(len(x));delta[ii,b,:,0]=0;win[ii,b,:,0]=0;direct[ii,b,0]=0
  # Primary uses passive, not inquiry frequencies.
  proper=(delta*pop[:,None,:,None]).sum(2);biased=(delta*pq[:,:,:,None]).sum(2);glo=self.gb[(np.arange(4)[None]!=b[:,None]).astype(int)]
  return dict(cond=delta,win=win,proper=proper,biased=biased,direct=direct,pooled=glo,emb=emb,pop=pop,purchase=pq,x=x,g=g,b=b)
 def message(self,q,h,v,case):
  c=case['c'];B=case['B'];g=int(q['g'][h]);b=int(q['b'][h]);base=get3(q['cond'][:,:,c],h,b,v);actual=np.array([dy(B,c,char,g) for char in (case['N'],case['L'],case['R'])],float)
  return dict(c=c,g=g,b=b,v=v,x=q['x'][h].copy(),emb=q['emb'][h,v].copy(),prior=base.copy(),err=actual-base,actual=actual,root=case['root'])
 def transfer(self,q,ids,msg,rawbase=None):
  b,v=msg['b'],msg['v'];d=q['proper'][ids];prior=partsvec(d,b,v) if rawbase is None else rawbase;w=gateinputs(msg['prior'],prior,np.mean(((q['x'][ids]-msg['x'])/self.sd)**2,axis=1),msg['err'],q['pop'][ids,msg['c']],msg['emb'],q['emb'][ids,v]);k=probs0(self.gate,w);return w,k,msg['err']*k
 def policy(self,q):
  v=q['proper'].copy();count=np.zeros_like(v);total=np.zeros_like(v);dist=np.zeros_like(v)
  for s in self.mem:
   b,a=s['b'],s['v'];ids=np.flatnonzero((q['b']==b)&(q['g']==s['g']))
   if not len(ids):continue
   f,k,cor=self.transfer(q,ids,s);sim=1/(1+f[:,-2]); # average, never multiplying repeated beliefs
   for t,(u,j) in enumerate(((a,0),(b,1),(a,1))):
    total[ids,u,j]+=sim*cor[:,t];count[ids,u,j]+=sim
  return v+total/np.maximum(count,1),v
def probs0(mod,x):
 with torch.no_grad():return mod(tensor(x)).numpy()

