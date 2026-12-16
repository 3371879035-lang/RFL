from core417 import *
from actor417 import ProbeNet,decide
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(4)
class Set:
 def __init__(self,raw,ix):
  self.root,self.x,self.c,self.n,o,conf,y,self.inc,self.ids,_=[a[ix] for a in raw]
  self.mu=y.mean(1);a,b=self.mu.T;self.h=np.where(np.maximum(a,b)<=0,0,np.where(a>b,1,np.where(b>a,2,3))).astype(int);self.y=conf;self.o=o
  self.freq=np.stack([(o==i).mean(1) for i in range(5)],-1).astype('float32');self.N=len(self.root);self.rare=(self.h!=0)|(self.inc==1);self.ri=np.flatnonzero(self.rare);self.seen=np.zeros(self.N,bool)
  # Exact expected value of nominating j over the executed 3 x 3 confirmation cross, not a max over measured futures.
  V=np.empty((self.N,8,2),'float32')
  for p in range(8):
   for j in (0,1):
    v=np.zeros(self.N)
    for td in range(3):
     for tc in range(3):
      C=self.c.copy();U=self.o[:,td,p,8].astype(int)-2
      if p<2:C[:,p,0]+=1;C[:,p,1]+=U
      C[:,j,0]+=1;C[:,j,1]+=conf[:,tc,j];kc=(self.inc!=0)&(C[:,0,1]>0);use=(C[:,j,1]>0)&(~kc|(C[:,j,1]*C[:,0,0]>C[:,0,1]*C[:,j,0]));v+=np.where(use,self.mu[:,j],np.where(kc,self.mu[:,0],0))-self.inc*self.mu[:,0]
    V[:,p,j]=v/9
  self.v=V;self.mask=np.arange(8)[None,:]<self.n[:,None]
 def sample(self,rg,n):
  i=rg.integers(self.N,size=n);wt=np.ones(n)
  if len(self.ri):
   which=rg.random(n)<.45;i[which]=rg.choice(self.ri,which.sum());wt=1/(.55+.45*self.rare[i]*self.N/len(self.ri))
  self.seen[i]=True;return i,wt
 def batch(self,i,wt):
  return [torch.as_tensor(np.ascontiguousarray(x)) for x in (self.root[i],self.x[i],self.h[i],self.freq[i],self.v[i],self.mask[i].astype('float32'),wt.astype('float32'))]
class Net(nn.Module):
 def __init__(self,r,p):
  super().__init__();self.r=nn.Linear(r,100);self.rh=nn.Linear(100,48);self.p=nn.Linear(p,48);self.f=nn.Linear(144,64);self.prior=nn.Linear(48,4);self.shared=nn.Linear(64,34);self.delta=nn.Linear(64,136)
 def forward(self,r,x):
  rr=self.rh(self.r(r).tanh()).tanh();p=self.p(x).tanh();g=self.f(torch.cat((rr[:,None].expand_as(p),p,p*rr[:,None]),-1)).tanh();v=self.delta(g).reshape(*g.shape[:2],4,34)+self.shared(g)[:,:,None,:];fire=v[...,:3].softmax(-1);s=v[...,3:27].reshape(*v.shape[:-1],8,3).softmax(-1);loc=torch.cat((fire[...,None,:2].expand(*v.shape[:-1],8,2),fire[...,None,2:3]*s),-1);L=torch.cat((loc,v[...,27:32].softmax(-1).unsqueeze(-2)),-2)
  return self.prior(rr).softmax(-1),L,4*torch.tanh(v[...,32:34]/4)
def loss(net,B,norm):
 r,x,h,f,y,mask,w=B;rm,rs,xm,xs=norm;pi,L,V=net((r-rm)/rs,(x-xm)/xs);b=len(h);ii=torch.arange(b);ll=L[ii,:,h];vh=V[ii,:,h];mix=(pi[:,None,:,None,None]*L).sum(2);val=(pi[:,None,:,None]*V).sum(2)
 def am(z):return (z*mask).sum(1)/mask.sum(1)
 ph=pi[ii,h].clamp_min(1e-9);marg=-(f*mix.clamp_min(1e-9).log()).sum(-1).mean(-1);con=-(f*ll.clamp_min(1e-9).log()).sum(-1).mean(-1);post=-ph.log()[:,None]+con-marg;err=(val-y);diff=(err[:,:,1]-err[:,:,0]).square();cv=(vh-y);cf=cv.square().mean(-1)+(cv[:,:,1]-cv[:,:,0]).square()
 vv=torch.stack((-ph.log(),am(post),am(marg),am(diff),am(con),am(cf),am(err.square().mean(-1))),1);scores=(vv*w[:,None]).mean(0);cond=((am(con)*.18+am(cf)*1.25)*(.4+.6*w)).mean()
 total=scores@scores.new_tensor([.36,.60,.35,1.,.02,.05,.4])+cond;return total,scores
@torch.no_grad()
def validation(net,ds,norm):
 v=np.zeros(7)
 for l in range(0,ds.N,128):
  ix=np.arange(l,min(l+128,ds.N));_,z=loss(net,ds.batch(ix,np.ones(len(ix))),norm);v+=z.numpy()*len(ix)
 v=v/ds.N;return float(v@[.20,.35,.25,1,0,0,0]),v.tolist()
def go(wire):
 start=time.monotonic();o=D/('wire_fit' if wire else 'fit1');o.mkdir();s=D/('wire_practice' if wire else 'practice1');meta=read(s/'audit.json');assert meta['complete'];data=[]
 for k,v in meta['shards'].items():
  assert sha(s/k)==v
  with np.load(s/k) as z:data.append([z[t] for t in ('root','probes','stats','num','obs','confirm','future','incumbent','ids','waves')])
 raw=[np.concatenate(z) for z in zip(*data)];m=raw[-1]%8==7;T=Set(raw,np.ones(len(m),bool) if wire else ~m);B=Set(raw,np.ones(len(m),bool) if wire else m);del raw,data
 rg=np.random.default_rng(4177713);torch.manual_seed(4170331);cuts=[1,2] if wire else [3,9,18,36];xx=T.x[T.mask];norm=tuple(torch.tensor(a.astype('float32')) for a in [T.root.mean(0),np.maximum(.15,T.root.std(0)),xx.mean(0),np.maximum(.15,xx.std(0))]);del xx
 net=Net(T.root.shape[-1],T.x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.008);st=[];losses=[];steps=0;ct={n:int((T.h==n).sum()) for n in range(4)};dump(o/'start.json',dict(fitdoc=sha(D/'FIT.md'),src={k:sha(D/k) for k in ('actor417.py','fit417.py','extract417.py')},input=sha(s/'audit.json'),cuts=cuts))
 for ep in range(1,cuts[-1]+1):
  nt=max(2,int(np.ceil(T.N/112)));tot=0
  for it in range(nt):
   ix,wt=T.sample(rg,112);obj,_=loss(net,T.batch(ix,wt),norm);opt.zero_grad();obj.backward();opt.param_groups[0]['lr']=.0002+.00115*(1+np.cos(np.pi*((ep-1)+it/nt)/cuts[-1]))/2;opt.step();tot+=obj.item();steps+=1
  losses.append(tot/nt)
  if ep in cuts:
   score,terms=validation(net,B,norm);w={k:a.numpy() for k,a in zip(('rm','rs','xm','xs'),norm)}
   for n in ('r','rh','p','f','prior','shared','delta'):
    layer=getattr(net,n);w[n+'w']=layer.weight.detach().numpy().T;w[n+'b']=layer.bias.detach().numpy()
   path=o/f'epoch{ep}.npz'
   with path.open('xb') as f:np.savez_compressed(f,**w)
   pi,L,V=ProbeNet(path).distributions(B.root[0],B.x[0]);r,x,*_=B.batch(np.array([0]),np.ones(1))
   with torch.no_grad():z=net((r-norm[0])/norm[1],(x-norm[2])/norm[3])
   gaps=[float(np.max(np.abs(t-d[0].numpy()))) for t,d in zip((pi,L,V),z)];assert max(gaps)<3e-5;st.append(dict(epoch=ep,score=score,breakdown=terms,sha=sha(path),max_export_error=max(gaps)));print(ep,score,flush=True)
 best=min(st,key=lambda t:t['score']);dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-start,steps=steps,draws=steps*112,train=T.N,valid=B.N,unique=int(T.seen.sum()),class_counts=ct,params=sum(a.numel() for a in net.parameters()),snapshots=st,loss=losses,epoch=best['epoch'],sha=best['sha']))
if __name__=='__main__':go(sys.argv[1]=='wire')

