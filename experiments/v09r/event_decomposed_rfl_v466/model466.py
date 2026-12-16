"""Public neural decoder. No root, branch, hidden environment state or grade in forward()."""
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
ST=15;PW=24;CTX=2*PW+16+8
def frames(z):
 a=np.zeros((14,ST),'f')
 if z:
  for t,(x,q,d) in enumerate(zip(z['state'],z['request'],z['executed'])):
   a[t,:8]=np.array(x)/[12,3,6,8,4,12,15,3];a[t,8+q]=1;a[t,12:]=[d/3,t/13,1]
 return a
def patch(p):
 a=np.zeros(PW,'f')
 for i,(src,j,v,b,rep) in enumerate(p):
  off=i*12;a[off:off+4]=[1,src/3,b/3,v/15];a[off+4+j]=1 if not rep else -1
 return a
def events(z):
 aa=[]
 for mask in (2,1):
  t=next((i for i,s in enumerate(z['state']) if not s[-1]&mask),14)
  aa.extend([min(t,14)/14,float(bool(z['bit']&mask))])
 return aa
def receipt(pair):
 if pair is None:return np.zeros(8,'f')
 return np.asarray(events(pair[0])+events(pair[1]),'f')
def inputs(v,parent,ans,mem):
 # First two frames streams of the bought pair are zero for unread or sealed.
 seq=np.concatenate([frames(v),frames(ans[0] if ans else None),frames(ans[1] if ans else None)],1)
 ctx=np.r_[patch(parent),patch(mem.get('tested',())),receipt(ans),mem.get('facts',[0]*8),[int(ans is not None),int(bool(mem)),*([0]*6)]].astype('f')
 return seq,ctx
def features(options):
 return np.stack([np.r_[patch(p),np.eye(4,dtype='f')[op]] for p,(op,t) in options]).astype('f'),np.array([t+1 for p,(op,t) in options],'i8')
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.GRU(3*ST,48,batch_first=True);self.mem=nn.Linear(CTX,32)
  self.decode=nn.Sequential(nn.Linear(48*2+32+PW+4,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
  self.event=nn.Linear(48,9);self.rank=nn.Linear(48,1)
 def forward(self,seq,ctx,feat,ix):
  h,_=self.enc(seq);b=len(seq);last=(seq[:,:,14]!=0).sum(1).long()-1
  glob=torch.cat([h[torch.arange(b),last],self.mem(ctx).tanh()],1)
  h=F.pad(h,(0,0,1,0));loc=h[torch.arange(b)[:,None],ix]
  z=self.decode(torch.cat([glob[:,None].expand(-1,ix.shape[1],-1),loc,feat],-1))
  return self.event(z),self.rank(z).squeeze(-1)
def predict(net,v,parent,ans,mem,options):
 seq,ctx=inputs(v,parent,ans,mem);f,i=features(options)
 with torch.no_grad():
  e,rank=net(*(torch.from_numpy(a)[None] for a in (seq,ctx,f,i)));e=e[0];pred=torch.cat([e[:,:4].softmax(-1),e[:,4:8].softmax(-1),e[:,8:].sigmoid()],1)
 return rank[0].numpy(),pred.numpy()
def optimize(net,opt,items,which):
 arrays=[torch.from_numpy(np.stack(x)) for x in zip(*items)]
 seq,ctx,f,i,y,rfl,ordinary=arrays;e,rank=net(seq,ctx,f,i)
 target=rfl if which=='rfl' else ordinary
 ce=F.cross_entropy(e[:,:,:4].transpose(1,2),y[:,:,0])+F.cross_entropy(e[:,:,4:8].transpose(1,2),y[:,:,1])+F.binary_cross_entropy_with_logits(e[:,:,8],y[:,:,2].float())
 score=F.mse_loss(rank,target)+.6*(-(target*4).softmax(1)*rank.log_softmax(1)).sum(1).mean()
 opt.zero_grad();(ce+2*score).backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()

