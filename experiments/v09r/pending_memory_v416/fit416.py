from shared416 import *
from actor416 import TestValue
from card416 import state
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(4)
def take(out):
 h=read(out/'audit.json');assert h['complete'] and all(sha(out/n)==v for n,v in h['shards'].items())
 fields=('base','stats','obs','judges','ids','waves');xs=[]
 for n in sorted(h['shards']):
  with np.load(out/n) as f:xs.append([f[k] for k in fields])
 return [np.concatenate(t) for t in zip(*xs)]
def calc(csum,cnt,mask,last):
 pos=(csum>0)&mask;d=csum[...,1]*cnt[...,0]-csum[...,0]*cnt[...,1]
 return np.where(pos[...,0]&pos[...,1],np.where(d>0,1,np.where(d<0,0,np.where(last==1,1,0))),np.where(pos[...,1],1,np.where(pos[...,0],0,-1))).astype(np.int64)
def vecobs(y):
 c=y[...,0].astype(int);u=y[...,1].astype(int);g=y[...,2].astype(int);s=np.where((c==3)&(u==0)&(g==0),15,(u+2)*3+g+1)
 e=np.concatenate((np.eye(16,dtype='float32')[s],np.eye(4,dtype='float32')[c],y[...,1:2]/2,y[...,2:]),-1)
 return e,s
class Data:
 def __init__(self,raw,idx):
  self.b,self.t,self.o,ys,self.ids,w=(z[idx] for z in raw);self.n=len(self.b);self.fu=np.stack([(ys==k).mean(1) for k in range(-2,3)],-1).astype('float32');self.mu=ys.mean(1)
  self.ra=(np.any(ys!=0,axis=(1,2)) & np.any(self.o[:,:,:,1]>0,axis=(1,2)));self.rr=np.flatnonzero(self.ra);self.ixseen=np.zeros(self.n,bool)
 def indices(self,rg,n):
  ix=rg.integers(self.n,size=n)
  if len(self.rr):
   mask=rg.random(n)<.5;ix[mask]=rg.choice(self.rr,mask.sum());wt=1/(.5+.5*self.ra[ix]*self.n/len(self.rr))
  else:wt=np.ones(n)
  self.ixseen[ix]=True;return ix,wt
 def pack(self,ix,t,z,first,wt):
  n=len(ix);ii=np.arange(n);bb=self.b[ix];st=self.t[ix].astype(int);c0=st[:,:,0];u0=st[:,:,1];E=np.eye(2,dtype=int);mu=np.column_stack((self.mu[ix],np.zeros(n)))
  v0=self.o[ix,t];v1=self.o[ix,z];e0,s0=vecobs(v0);_,s1=vecobs(v1);obs=e0[ii,first];af=E[first]
  Uafter=np.empty((n,2,2));Kafter=np.empty((n,2),int);D=np.zeros((n,2,3,2),'float32');D1=np.zeros_like(D)
  for j in (0,1):
   jmask=np.broadcast_to(E[j],(n,2));ut=u0+jmask*v0[:,j,1,None].astype(int);ct=c0+jmask;ka=calc(ut,ct,jmask>0,np.full(n,-1));Kafter[:,j]=ka;va=mu[ii,ka];D[:,j,0,0]=ka!=-1;D[:,j,0,1]=va
   for kk in (0,1):
    km=E[kk];k2=calc(ut+km*v1[:,kk,1,None].astype(int),ct+km,(jmask+km)>0,ka);vb=mu[ii,k2];Uafter[:,j,kk]=k2
    D[:,j,1+int(j!=kk),0]=k2!=-1;D[:,j,1+int(j!=kk),1]=vb
  kbase=Kafter[ii,first];after=Uafter[ii,first].astype(int)
  D1[:,:,0,0]=after!=kbase[:,None];D1[:,:,0,1]=mu[ii[:,None],after]-mu[ii,kbase,None]
  xs=[]
  for mode in (0,1,2):
   side=np.arange(2)[None,:];qq=np.broadcast_to(np.array([mode==0,mode==1,mode==2],float),(n,2,3));bs=af if mode else np.zeros_like(af);ks=(kbase[:,None]==side) if mode==2 else np.zeros_like(af)
   tail=np.concatenate((qq,bs[:,:,None],bs[:,::-1,None],ks[:,:,None],ks[:,::-1,None],np.broadcast_to((obs if mode==2 else np.zeros_like(obs))[:,None,:],(n,2,39))),-1);xs.append(np.concatenate((bb,tail),-1))
  X=np.stack(xs).astype('float32');tar=np.stack((D,D1,D1));msk=np.ones_like(tar[:,:,:,:,0]);msk[1:,:,:,1:]=0.
  to=lambda x:torch.from_numpy(np.ascontiguousarray(x))
  return to(X),to(tar),to(msk),to(np.stack((s0,s1,s1))),to(self.fu[ix]),to(wt.astype('float32'))
class Net(nn.Module):
 def __init__(self,d):
  super().__init__();self.a=nn.Linear(d,96);self.b=nn.Linear(96,56);self.c=nn.Linear(56,27)
 def forward(self,x):return self.c(self.b(self.a(x).tanh()).tanh())
def loss(net,bat,mn,sc):
 x,y,mask,obs,fu,wi=bat;z=net((x-mn)/sc);cf=z[...,21:24];pay=4*z[...,24:27].tanh();g=cf.sigmoid()*pay;ch=y[...,0];d=y[...,1];err=g-d;cl=-z[...,:16].log_softmax(-1).gather(-1,obs[...,None]).squeeze(-1);uf=-(fu[None]*z[...,16:21].log_softmax(-1)).sum(-1)
 def av(arr):return (arr*mask).sum((2,3))/mask.sum((2,3))
 vals=torch.stack((cl.mean(2),uf.mean(2),av(F.binary_cross_entropy_with_logits(cf,ch,reduction='none')),av(ch*(pay-d).square()),av(err.square()),av((err-err.flip(2)).square())),2)
 vv=(vals*wi[None,:,None]).mean(1);total=vv.mean(0)@vv.new_tensor([.12,.20,.30,.8,1.,.75]);metric=(vv[:,4]+.5*vv[:,5]).mean()
 return total,metric,vv
def export(net,mn,sc,path):
 z=dict(mean=mn.numpy(),scale=sc.numpy())
 for key in 'abc':
  layer=getattr(net,key);z[key+'w']=layer.weight.detach().numpy().T;z[key+'b']=layer.bias.detach().numpy()
 with path.open('xb') as f:np.savez_compressed(f,**z)
@torch.no_grad()
def evaluate(net,data,mn,sc):
 vs=np.zeros((3,6));n=0
 for t in range(4):
  for offset in (1,2,3):
   for first in (0,1):
    for l in range(0,data.n,256):
     ix=np.arange(l,min(l+256,data.n));m=len(ix);b=data.pack(ix,np.full(m,t),np.full(m,(t+offset)%4),np.full(m,first),np.ones(m));_,_,v=loss(net,b,mn,sc);vs+=v.numpy()*m;n+=m
 vs/=n;return float((vs[:,4]+.5*vs[:,5]).mean()),vs.tolist()
def go(wire):
 src=P/('wire_practice' if wire else 'practice1');out=P/('wire_fit' if wire else 'fit1');out.mkdir();start=time.monotonic();torch.manual_seed(4160651);rg=np.random.default_rng(4161357);raw=take(src);mask=raw[-1]%8==7;A=Data(raw,np.ones(len(mask),bool) if wire else ~mask);Vv=Data(raw,np.ones(len(mask),bool) if wire else mask);del raw
 cuts=[1,2] if wire else [3,9,18,36];dump(out/'start.json',dict(wire=wire,practice=sha(src/'audit.json'),snapshots=cuts,sources={n:sha(P/n) for n in ('LEARNING.md','card416.py','actor416.py','fit416.py')}))
 n=min(8192,max(A.n,32));ix=rg.integers(A.n,size=n);t=rg.integers(4,size=n);z=(t+rg.integers(1,4,size=n))%4;first=rg.integers(2,size=n);X=A.pack(ix,t,z,first,np.ones(n))[0].reshape(3*n*2,-1);mn=X.mean(0);sc=X.std(0).clamp_min(.16)
 # Independent literal public representation matches the batch training representation.
 b=A.pack(ix[:1],t[:1],z[:1],first[:1],np.ones(1))[0];i=ix[0];j=int(first[0]);o=A.o[i,t[0],j]
 for h in (0,1):
  for mode,(past,receipt) in enumerate([(None,None),(j,None),(j,o)]):np.testing.assert_array_equal(state(A.b[i],A.t[i],h,past,receipt),b[mode,0,h].numpy())
 net=Net(len(mn));opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.009);steps=0;draws=0;ck=[];losses=[]
 for ep in range(1,cuts[-1]+1):
  niter=max(2,int(np.ceil(A.n/160)));total=0.
  for it in range(niter):
   ix,wt=A.indices(rg,160);t=rg.integers(4,size=160);z=(t+rg.integers(1,4,size=160))%4;ff=rg.integers(2,size=160);bat=A.pack(ix,t,z,ff,wt);opt.param_groups[0]['lr']=.00025+.00115*(1+np.cos(np.pi*((ep-1)+it/niter)/cuts[-1]))/2
   ll,_,vv=loss(net,bat,mn,sc);opt.zero_grad();ll.backward();opt.step();total+=float(ll.detach());steps+=1;draws+=160
  losses.append(total/niter)
  if ep in cuts:
   score,ls=evaluate(net,Vv,mn,sc);p=out/f'epoch_{ep}.npz';export(net,mn,sc,p);X=bat[0][0,:4].reshape(8,-1)
   outz=net((X-mn)/sc).detach().numpy();g=TestValue(p).forward(X.numpy())['g'];gap=float(np.max(abs(g-(1/(1+np.exp(-outz[:,21:24])))*4*np.tanh(outz[:,24:27]))));assert gap<2e-5
   ck.append(dict(epoch=ep,validation=score,breakdown=ls,sha=sha(p),export_error=gap));print(ep,score,flush=True)
 best=min(ck,key=lambda s:s['validation']);dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,steps=steps,draws=draws,training=A.n,validation=Vv.n,unique_seen=int(A.ixseen.sum()),rare_train=len(A.rr),parameters=sum(q.numel() for q in net.parameters()),snapshots=ck,selected=best['epoch'],sha=best['sha'],training_loss=losses))
if __name__=='__main__':go(sys.argv[1]=='wire')

