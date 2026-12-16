"""Learn predictive task-response profiles on real previously executed trials, never on blind outcomes."""
from common414 import *
from actor414 import Actor
def load_data():
 groups=[];sizes=[]
 for kind in ('old','new'):
  fold=H/('data_'+kind);ss=read(fold/'exit.json');assert ss['complete'];d=[]
  for n,h in sorted(ss['shards'].items()):
   f=fold/n;assert sha(f)==h
   with np.load(f,allow_pickle=False) as x:d.append([x[k] for k in ('ctx','X','Q','N','S','Y','ids')])
  g=[np.concatenate(z) for z in zip(*d)];groups.append(g);sizes.append(len(g[0]))
 assert set(groups[0][-1]).isdisjoint(set(groups[1][-1]))
 return [np.concatenate(z) for z in zip(*groups)],sizes
def run():
 import torch
 from torch import nn
 out=H/'fit1';out.mkdir();t=time.monotonic();dump(out/'start.json',dict(data={k:sha(H/('data_'+k)/'exit.json') for k in ('old','new')},files={k:sha(H/k) for k in ('MODEL.md','PROTOCOL.md','actor414.py','features414.py','fit414.py','build414.py')}))
 (c,x,q,n,s,y,rt),sizes=load_data();mask=np.arange(x.shape[1])[None,:]<n[:,None];X0=x[mask];cm=c.mean(0,dtype='float64');cs=np.maximum(c.std(0,dtype='float64'),.1);xm=X0.mean(0,dtype='float64');xs=np.maximum(X0.std(0,dtype='float64'),.1);weight=np.r_[np.full(sizes[0],1/sizes[0]),np.full(sizes[1],1/sizes[1])]
 hist=(weight[:,None,None]*y/n[:,None,None]).sum((0,1));off=np.log((hist+1e-5)/(hist.sum()+16e-5));theta={}
 torch.set_num_threads(4);torch.manual_seed(4140443);npgen=np.random.default_rng(4140479)
 C=torch.from_numpy(((c-cm)/cs).astype('float32'));X=torch.from_numpy(((x-xm)/xs).astype('float32'));Q=torch.from_numpy(q.astype('int64'));N=torch.from_numpy(n.astype('int64'));S=torch.from_numpy(s.astype('int64'));Y=torch.from_numpy(y.astype('float32')/4);valid=torch.from_numpy(mask)
 class Net(nn.Module):
  def __init__(self):
   super().__init__();self.c=nn.Linear(C.shape[-1],48);self.p=nn.Linear(48,4);self.a=nn.Linear(48+X.shape[-1],96);self.b=nn.Linear(96,64);self.o=nn.Linear(64,64)
   with torch.no_grad():self.o.bias.copy_(torch.from_numpy(np.tile(off,4)).float())
  def forward(self,c,x):
   h=self.c(c).tanh();lp=self.p(h).log_softmax(-1);z=torch.cat([h.unsqueeze(1).expand(-1,x.shape[1],-1),x],-1);z=self.b(self.a(z).tanh()).tanh()
   lpz=self.o(z).view(len(c),x.shape[1],4,16).log_softmax(-1);return lp,lpz
 net=Net();opt=torch.optim.AdamW(net.parameters(),lr=.0015);logs=[];nn0,nn1=sizes
 for ep in range(16):
  seq=np.concatenate([npgen.integers(nn0,size=nn1),nn0+np.arange(nn1)]);npgen.shuffle(seq);ssum=np.zeros(4);kcnt=0
  for lo in range(0,len(seq),192):
   ii=torch.from_numpy(seq[lo:lo+192]);bs=len(ii);ar=torch.arange(bs);p,law=net(C[ii],X[ii]);qj,qo=Q[ii].T;aj=(torch.rand(bs)*N[ii]).long();ao=S[ii,ep%2,aj];v=valid[ii];y=Y[ii]
   lq=law[ar,qj,:,qo];la=law[ar,aj,:,ao];wq=(p+lq).log_softmax(1);wa=(wq+la).log_softmax(1)
   def loss(w):
    mix=torch.logsumexp(w[:,None,:,None]+law,2)
    return -((y*mix).sum(-1)*v).sum(-1).div(N[ii]).mean()
   l0,l1,l2=loss(p),loss(wq),loss(wa)
   paid=-.5*((p+lq).logsumexp(1)+(wq+la).logsumexp(1)).mean()
   obj=(l0+l1+l2)/3+.15*paid;opt.zero_grad();obj.backward();opt.step()
   ssum+=bs*np.array([l0.item(),l1.item(),l2.item(),paid.item()]);kcnt+=bs
  logs.append((ssum/kcnt).tolist());print(ep+1,logs[-1],flush=True)
 D=dict(cm=cm,cs=cs,xm=xm,xs=xs)
 for name in ('c','p','a','b','o'):
  layer=getattr(net,name);D[name+'w']=layer.weight.detach().numpy().T;D[name+'b']=layer.bias.detach().numpy()
 path=out/'response_profiles.npz'
 with path.open('xb') as f:np.savez_compressed(f,**D)
 ff=Actor(path);probs=ff.law(c[-1],x[-1]);pp,zz=net(C[-1:],X[-1:]);err=[float(np.max(abs(probs[0]-pp[0].exp().detach().numpy()))),float(np.max(abs(probs[1]-zz[0].exp().detach().numpy().transpose(1,0,2))))];assert max(err)<1e-5
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-t,roots_old_new=sizes,old_new_programs=[int(mask[:nn0].sum()),int(mask[nn0:].sum())],new_composite_program_examples=int(mask[nn0:,6:].sum()),passes=16,draws_per_epoch=2*nn1,parameters=sum(t.numel() for t in net.parameters()),nll_training_only=logs,portable_error=err,model=sha(path)))
if __name__=='__main__':run()

