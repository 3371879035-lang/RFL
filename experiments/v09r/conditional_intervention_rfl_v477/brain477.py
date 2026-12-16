from features477 import *
roles=['rfl','ordinary','scalar']
def history(H):
 rows=[]
 for a in H:
  vis=a['seq'] is not None
  rows.append([*(np.ravel(a['seq']) if vis else [0]*90),*a['origin'],*a['summary'],*a['executed'],a['hit'],a['local'],int(vis)])
 return np.array(rows,'f')
def dataset(rows):
 R=[];Q=[];Y=[];wt=[]
 for z in rows:
  y=np.array(z['targets']);m=y.mean(0);n=z['n'];H=z['hist'];h=history(H)
  target=[]
  for j in range(len(m)):
   f=y[:,j,2]==0
   w=y[:,j,5];pos=w>=0
   target.append([*m[j,:3],y[f,j,3].mean() if f.any() else .5,m[j,4],w[pos].mean() if pos.any() else -1])
  R.append(np.stack([h,history([hide(a) for a in H]),history([H[0],*map(hide,H[1:])])]))
  Q.append(np.pad(np.asarray(z['ds']),((0,14-len(m)),(0,0))))
  Y.append(np.pad(np.asarray(target),((0,14-len(m)),(0,0))))
  # Oversample informative training contexts but retain ties.
  gap=np.ptp(y[:2,:n,2].mean(0));ok=np.sign(y[:2,:n,2].mean(0)-m[0,2])*np.sign(y[2:,:n,2].mean(0)-m[0,2])
  wt.append(1+2*gap*(ok>0).any())
 return [np.array(x,'f') for x in (R,Q,Y)],np.array(wt)
def train(rows,updates=2400):
 import torch,copy
 from torch import nn
 import torch.nn.functional as F
 torch.set_num_threads(1);torch.manual_seed(477);ts=time.time_ns()
 arr,weights=dataset(rows);hist,q,y=map(torch.tensor,arr)
 class Net(nn.Module):
  def __init__(self):
   super().__init__();self.e=nn.Linear(hist.shape[-1],48);self.ask=nn.Linear(124,48);self.trunk=nn.Linear(48*3+124,64);self.out=nn.Linear(64,13)
  def forward(self,h,x,n):
   v=self.e(h).tanh();u=self.ask(x).tanh()
   score=(v*u[:,None,:]).sum(-1)*.35
   w=score.masked_fill(torch.arange(4)[None,:]>=n[:,None],-1.e6).softmax(1)
   c=torch.cat([(w[:,:,None]*v).sum(1),v[:,0],v[torch.arange(len(n)),n-1],x],1)
   return self.out(self.trunk(c).tanh())
 model=Net();nets=[model,copy.deepcopy(model)];opt=[torch.optim.AdamW(m.parameters(),lr=.0012) for m in nets]
 rnd=np.random.default_rng(477);N=128;sz=np.array([len(z['ds']) for z in rows]);cs=np.array([z['n'] for z in rows])
 for step in range(updates):
  r=rnd.choice(len(rows),N,p=weights/weights.sum());n=rnd.integers(1,5,N);mode=rnd.choice(3,N,p=[.7,.12,.18])
  limit=np.where((mode==0)&(n==4),sz[r],cs[r]);j=rnd.integers(limit);i=rnd.integers(np.maximum(1,limit-1));i+=(i>=j)&(limit>1);i=np.where((j>0)&(rnd.random(N)<.45),0,i)
  J=y[r,j];I=y[r,i];t=J[:,:3];diff=t-I[:,:3];h=hist[r,mode];x=torch.cat([q[r,j],q[r,i]],1);n=torch.tensor(n)
  for k,(m,o) in enumerate(zip(nets,opt)):
   a=m(h,x,n)
   loss=F.binary_cross_entropy_with_logits(a[:,:3],t)+((1-t[:,2])*(a[:,3].sigmoid()-J[:,3])**2).mean()+.3*F.binary_cross_entropy_with_logits(a[:,4],J[:,4])
   mask=J[:,5]>=0
   if mask.any():loss+=.4*F.binary_cross_entropy_with_logits(a[mask,12],J[mask,5])
   if k==0:
    with torch.no_grad():before=m(h,x,(n-1).clip(min=1))[:,5:8].tanh()
    d=a[:,5:8].tanh();res=a[:,8:11].tanh()
    loss+=2*F.mse_loss(d,diff)+F.mse_loss(res,(diff-before)*(n>1)[:,None])
    g=diff[:,2];loss+=(g.abs()*F.softplus(-a[:,11]*g.sign())+.2*(a[:,11].tanh()-g)**2).mean()
   else:
    loss+=F.binary_cross_entropy_with_logits(a[:,5:8],t)+F.binary_cross_entropy_with_logits(a[:,8:11],I[:,:3])+F.binary_cross_entropy_with_logits(a[:,11],t[:,2])
   o.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2);o.step()
 checks=[]
 for m,role in zip(nets,roles):
  path=D/('short_'+role+'.npz');assert not path.exists()
  np.savez(path,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
  true=m(h,x,n).detach().numpy()
  err=max(float(abs(forward(role,h[k,:n[k]].numpy(),x[k:k+1].numpy())[0]-true[k]).max()) for k in range(N));assert err<2e-5;checks.append(err)
 put('short_fit.json',dict(start=ts,end=time.time_ns(),updates=updates,parameters=sum(p.numel() for p in model.parameters()),roots=len(rows),physical=sum(z['steps'] for z in rows),inference_max_error=checks))
@functools.lru_cache(None)
def params(role):return dict(np.load(D/('short_'+('ordinary' if role=='scalar' else role)+'.npz')))
def sig(x):return 1/(1+np.exp(-np.clip(x,-35,35)))
def forward(role,h,x):
 p=params(role)
 def lin(a,k):return a@p[k+'.weight'].T+p[k+'.bias']
 v=np.tanh(lin(h,'e'));u=np.tanh(lin(x,'ask'));s=.35*u@v.T;w=np.exp(s-s.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
 z=np.c_[w@v,np.broadcast_to(np.r_[v[0],v[-1]],(len(x),96)),x]
 return lin(np.tanh(lin(z,'trunk')),'out'),w
def predict(role,H,ds,i):
 h=history(H);x=np.array([list(q)+list(ds[i]) for q in ds],'f')
 a,w=forward(role,h,x);p=sig(a);d=p[:,:3]-p[i,:3];change=d*0
 if role=='rfl':
  pre=np.tanh(forward(role,h[:-1],x)[0][:,5:8]) if len(h)>1 else np.tanh(a[:,5:8])
  change=np.tanh(a[:,8:11]) if len(h)>1 else d*0
  d=.55*np.tanh(a[:,5:8])+.3*(pre+change)+.15*d
  d[:,2]=.9*d[:,2]+.1*np.tanh(a[:,11]);d[i]=0;change[i]=0
  p[:,:3]=.5*p[:,:3]+.5*np.clip(p[i,:3]+d,0,1)
 else:
  p[:,:3]=(p[:,:3]+p[:,5:8])/2
  p[i,:3]=(2*p[i,:3]+p[:,8:11].mean(0))/3
  p[:,2]=(2*p[:,2]+p[:,11])/3;d=p[:,:3]-p[i,:3]
 return dict(repair=p[:,12],prob=p[:,:3].astype(float),dur=p[:,3],support=p[:,4],delta=d,change=change,pointer=w)
if __name__=='__main__':train(read('short_samples.json'))
