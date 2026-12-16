from learn433 import *
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3);torch.set_num_interop_threads(1);torch.manual_seed(4330071)
class Learner(nn.Module):
 def __init__(self,p,mu,sd,K=16):
  super().__init__();self.net=nn.Sequential(nn.Linear(p,96),nn.ReLU(),nn.Linear(96,64),nn.ReLU(),nn.Linear(64,K));self.t=nn.Parameter(torch.randn(K,25)*.25);self.h=nn.Parameter(torch.randn(K,3)*.15);self.m=nn.Parameter(torch.randn(K,25,24,3)*.20);self.obs=nn.Parameter(torch.zeros(25,24));self.register_buffer('mean',torch.tensor(mu));self.register_buffer('sd',torch.tensor(sd))
 def loss(self,batch):
  x,z,j,m,h,y=map(torch.from_numpy,batch);p=self.net((x-self.mean)/self.sd).softmax(-1);T=self.t.softmax(-1);H=self.h.softmax(-1);l=self.m[:,z,j,:].permute(1,0,2).softmax(-1);ix=torch.arange(len(x));w=p*T[:,z].T;zsum=w.sum(1);w=w/zsum[:,None];mf=m.clamp(max=2);seen=(m!=3);fm=l[ix,:,mf];f=(fm*w).sum(1);w2=torch.where(seen[:,None],w*fm/f[:,None],w)
  def cross(k):
   ph=k@H;py=k@T;return -torch.log(ph[ix,h]).mean()-torch.log(py.gather(1,y)).mean()
  predict=.5*(cross(w)+cross(w2));aux=-torch.log(zsum).mean()-(seen*torch.log(f)).mean()+F.binary_cross_entropy_with_logits(self.obs[z,j],seen.float());return predict+.45*aux,predict
 def export(self,path):
  a=lambda t:t.detach().cpu().numpy();params={k:a(getattr(self,k)) for k in ('t','h','m','obs','mean','sd')}
  for i,layer in enumerate(self.net[::2]):params['w'+str(i)]=a(layer.weight).T;params['b'+str(i)]=a(layer.bias)
  np.savez(path,**params)
def main():
 o=HERE/'fit';o.mkdir();d=loadgroup('DR');fold=np.array([divide(v) for v in d['ids']]);tr=Sampler(d,fold!=0,433229);dv=Sampler(d,fold==0,433918);fixed=[dv.sample(384) for _ in range(24)];# no external C and no new native results
 # Scale public context features on training only, with a fixed lower bound for constant categorical features.
 xx=tr.sample(12000)[0];mu=xx.mean(0);sd=np.maximum(xx.std(0),.15);mod=Learner(len(mu),mu,sd);opt=torch.optim.AdamW(mod.parameters(),lr=.001,weight_decay=.001)
 def validate():
  with torch.no_grad():return float(np.mean([float(mod.loss(v)[1]) for v in fixed]))
 init=validate();report=[];started=time.monotonic();active=0;steps=0;thresholds=[300,900,1800];np.savez_compressed(o/'training_ids.npz',train=tr.root,dev=dv.root);write(o/'start.json',dict(seconds=thresholds,batch=384,seed=4330071,init=init,root_counts=[len(tr.root),len(dv.root)],eligible=[len(tr.ok),len(dv.ok)],param=sum(p.numel() for p in mod.parameters()),code={n:sha(HERE/n) for n in ['PROTOCOL.md','math.md','learn433.py','train433.py','extract433.py']},data=sha(HERE/'data'/'bound.json')))
 for lim in thresholds:
  tt=time.monotonic();budget=lim-active
  while time.monotonic()-tt<budget:
   opt.zero_grad(set_to_none=True);loss,main=mod.loss(tr.sample(384));loss.backward();opt.step();steps+=1
   if steps%1500==0:print('optim',steps,round(active+time.monotonic()-tt,1),float(main.detach()),flush=True)
  active+=time.monotonic()-tt;f=o/f'net_{lim}.npz';mod.export(f);val=validate();report.append(dict(seconds=active,limit=lim,steps=steps,sampled_blocks=steps*384,dev=val,file=f.name,sha=sha(f)));write(o/f'ck_{lim}.json',report[-1]);print(report[-1],flush=True)
 best=min(report,key=lambda r:r['dev']);write(o/'done.json',dict(complete=True,selected=best,checkpoints=report,initial=init,active=active,wall=time.monotonic()-started,start=sha(o/'start.json')))
if __name__=='__main__':main()
