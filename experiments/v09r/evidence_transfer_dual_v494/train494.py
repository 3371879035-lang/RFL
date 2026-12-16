from core494 import *
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(4)
class Model(nn.Module):
 def __init__(self):
  super().__init__()
  def tower(n):return nn.Sequential(nn.Linear(n,144),nn.ReLU(),nn.Linear(144,144),nn.ReLU())
  self.ev=tower(WID);self.op=tower(X)
  self.query=nn.Linear(144,144);self.kv=nn.Linear(144,288)
  self.mix=nn.Sequential(nn.Linear(432,144),nn.ReLU(),nn.Linear(144,144),nn.ReLU(),nn.Linear(144,14))
 def forward(self,m,x):
  a=self.ev(m);b=self.op(x)
  k,v=self.kv(a).chunk(2,-1)
  dots=(self.query(b)@k.transpose(1,2))/12
  att=dots.masked_fill((m[:,:,41]==0)[:,None,:],-1e4).softmax(-1)
  u=att@v
  raw=self.mix(torch.cat((u,b,u*b),-1))
  valid=(x[:,:,76:77]>0).float()
  def avg(v):return (v*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
  g=avg(raw[:,:,11:14]);mu=g[:,:,:1].sigmoid()
  d=raw[:,:,2:3].sigmoid();d=(d-avg(d))*valid
  alpha=torch.minimum(mu/(-d.amin(1,keepdim=True)).clamp(min=1e-6),(1-mu)/d.amax(1,keepdim=True).clamp(min=1e-6)).clamp(max=1.)
  escape=torch.logit(mu+d*alpha,eps=1.e-6)
  h=raw[:,:,9:11]
  return torch.cat([raw[:,:,:2],escape,raw[:,:,3:9],g[:,:,1:]+h-avg(h)],2)
def data(k):
 rows=[p for j in range(k+1) for b in raw('fit%d.pkl'%j) for p in b['pts']]
 # Both views have one target, not outcome differences between unrelated tapes
 n=len(rows);m=np.array([[p['pre'],p['post']] for p in rows])
 x=np.zeros((n,2,MAXQ,X),'f');t=np.zeros((n,MAXQ,11),'f');a=np.zeros_like(t);u=np.zeros((n,MAXQ,1),'f')
 for l,p in enumerate(rows):
  h=len(p['Q']);x[l,0,:h]=p['x'];x[l,1,:h]=p['xpost'];u[l,p['free']]=1
  y=p['y'];mask=y>=0
  t[l,:h,:9]=(y*mask).sum(0)/mask.sum(0).clip(1)
  a[l,:h,:9]=mask.mean(0)
  z=np.mean(p['losses'],0);ix=p['js']
  t[l,ix,9]=z[0]-z[:3];a[l,ix,9]=1
  if len(z)==5:t[l,ix[1:],10]=z[0]-z[3:];a[l,ix[1:],10]=1
 return [torch.from_numpy(v) for v in (m,x,t,a,u)]
snr=dict(direct=dict(weight=.2),pair=dict(weight=.2),relative=dict(reliability=1.),contrast=1.)
scale=torch.tensor([snr[key]['weight'] for key in ('direct','pair')])
def loss(raw,t,a,u,rfl):
 logits=raw[:,:,:,:9];b=t[:,None,:,:9].expand_as(logits);w=a[:,None,:,:9]
 abs_loss=(F.binary_cross_entropy_with_logits(logits,b,reduction='none')*w).sum((0,1,2))/(2*w.sum((0,1,2))).clamp(min=1)
 hv=raw[:,:,:,9:]-t[:,None,:,9:];hw=a[:,None,:,9:]

 base=abs_loss.mean()+(((hv.square()*hw).sum((0,1,2))/(2*hw.sum((0,1,2))).clamp(min=1))*scale).mean()
 if not rfl:return base
 # Center residuals over untouched actions. No pseudo-label from different rolls.
 # Hinge uses read-before only as a comparator; it cannot reward degrading that view.
 e=logits.sigmoid()[:,:,:,2]-b[:,:,:,2];m=u[:,:,0];n=m.sum(1)
 ctr=(e*m[:,None,:]).sum(-1)/n[:,None]
 centered=((e-ctr[:,:,None]).square()*m[:,None,:]).sum(-1)/n[:,None]
 pairs=2*n/(n-1)*centered[:,1]
 # zero-sum H contrast on the two common random continuations
 vh=hv[:,:,:,0];mask=(a*u)[:,:,9];gap=((vh*mask[:,None,:]).sum(-1)/2)
 rel=(((vh-gap[:,:,None]).square()*mask[:,None,:]).sum(-1)/2)
 def improve(scores):
  with torch.no_grad():ref=scores[:,0].clone()
  return (scores[:,1]+F.relu(scores[:,1]-ref)).mean()
 pe=(logits[:,1].sigmoid()-t[:,:,:9]).square();pw=a[:,:,:9]*u
 process=(pe*pw).sum()/pw.sum().clamp(min=1)
 return base+process+ctr.square().mean()+snr['contrast']*(improve(centered)+pairs.mean())+scale[0]*snr['relative']['reliability']*improve(rel)
def train(k):
 mats=data(k);n=len(mats[0]);print('samples',n,flush=True)
 stats=[]
 for arm in ['s','r']:
  torch.manual_seed(494);model=Model()
  opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.01)
  rng=np.random.default_rng(903);updates=[350,650,950][k]
  for step in range(updates):
   idx=rng.integers(n,size=32)
   m,x,t,a,u=[v[idx] for v in mats]
   if k>0:
    # expose both policies to genuine information-withheld views, not synthetic events
    ids=torch.rand(32)<.2
    last=(m[:,1,:,41]>0).sum(1)-1
    m[ids,1,last[ids],42:222]=0;x[ids,1,:,BASE:]=x[ids,0,:,BASE:]
   raw=model(m.flatten(0,1),x.flatten(0,1)).view(32,2,MAXQ,11)
   L=loss(raw,t,a,u,arm=='r')
   opt.zero_grad();L.backward()
   if step==0:
    g=float(model.ev[0].weight.grad.norm());assert g>0
   nn.utils.clip_grad_norm_(model.parameters(),1.)
   opt.step()
   if step==int(.80*updates):opt.param_groups[0]['lr']=.00025
  with torch.no_grad():
   weights={a:t.numpy().copy() for a,t in model.state_dict().items()}
   if arm=='s':ref=weights
   model.eval()
   count=int((x[0,1,:,76]>0).sum())
   gap=float(abs(head(weights,m[0,1].numpy(),x[0,1,:count].numpy())-model(m[:1,1],x[:1,1])[0,:count].numpy()).max())
   unscaled=gap
   xx=x[0,1,:count].numpy();mm=m[0,1].numpy()
   y=head(weights,mm,xx)
   v=model(m[:1,1],x[:1,1,:count])[0].numpy()
   output_gap=max(abs(prob(y[:,:9])-prob(v[:,:9])).max(),abs(y[:,9:]-v[:,9:]).max())
   model.double()
   double=head({j:v.astype('d') for j,v in weights.items()},mm.astype('d'),xx.astype('d'))
   gap=float(abs(double-model(m[:1,1].double(),x[:1,1,:count].double())[0].numpy()).max())
   assert gap<.0001 and output_gap<.00001
   eq=sum((ref[a]==v).sum().item() for a,v in weights.items())
   row=dict(arm=arm,params=sum(z.numel() for z in model.parameters()),updates=updates,seed=494,n=n,gradient=g,identical=eq,gap=gap,raw32gap=unscaled,prob_cost_gap=float(output_gap),loss=L.item())
   print(row,flush=True);stats.append(row)
   name=arm+str(k)+'.npz'
   if Path(name).exists():
    old=np.load(name)
    assert all(np.array_equal(v,old[j]) for j,v in weights.items())
    continue
   np.savez(name,**weights,temp=np.float32(1))
 put('training%d.json'%k,stats)
if __name__=='__main__':train(int(sys.argv[1]))
