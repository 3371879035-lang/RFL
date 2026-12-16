"""Only public trajectories, edits and purchased evidence cross this boundary."""
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from native467 import absolute,proposals
torch.set_num_threads(1)
def bits(z):
 b=z['bit'];return np.array([bool(b&2),bool(b&1),b==3],dtype='f')
def event(z):
 loss=[next((t/14 for t,x in enumerate(z['state']) if not x[-1]&m),1.) for m in (2,1)]
 return [*bits(z),*loss]
def facts(pair):return np.array(event(pair[0])+event(pair[1]) if pair else [0]*10,'f')
def seq(v):
 x=np.zeros((14,16),'f');l=len(v['state']);x[:l,:8]=np.asarray(v['state'])/[12,3,6,8,4,12,15,3]
 x[np.arange(l),8+np.asarray(v['request'])]=1;x[:l,12]=np.asarray(v['executed'])/3;x[:l,13]=np.arange(l)/13;x[:l,14]=1;x[:l,15]=np.asarray(v['submitted'])/3
 return x
def program(pg):
 v=np.zeros((2,19),'f')
 for k,(q,j,val,d,rep) in enumerate(pg):
  v[k,q]=1;v[k,4+d]=1;v[k,8+j]=1;v[k,16:]=[val/[12,3,6,8,4,12,15,3][j],rep,1]
 return v.reshape(-1)
def context(v,ans,mem):
 return np.r_[event(v),facts(ans),facts(mem.get('pair')),program(mem.get('p',())),float(ans is not None),float(bool(mem))].astype('f')
def options(v,parent):
 tab=proposals(v,parent);return list(tab.items())
def encode(v,opts):
 x=np.asarray(v['state']);rq=np.asarray(v['request']);memo={}
 def code(c):
  if c not in memo:
   q,j,val,d,rep=c;ix=np.flatnonzero((rq==q)&(x[:,j]==val));ix=ix if rep else ix[:1]
   m=np.zeros(14,'f');m[ix]=1;memo[c]=np.r_[program((c,))[:19],m].astype('f')
  return memo[c]
 zero=np.zeros(33,'f');a=np.stack([np.r_[code(p[0]) if p else zero,code(p[1]) if len(p)>1 else zero,np.eye(4,dtype='f')[op],(t+1)/14] for p,(op,t) in opts]);i=np.array([t+1 for p,(op,t) in opts],'i8')
 return a.astype('f'),i
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.gru=nn.GRU(16,40,batch_first=True);self.ctx=nn.Linear(65,32);self.body=nn.Sequential(nn.Linear(80+32+71,112),nn.SiLU(),nn.Linear(112,64),nn.SiLU());self.out=nn.Linear(64,6)
 def forward(self,x,c,f,i):
  h,_=self.gru(x);idx=torch.arange(len(x));glob=h[idx,x[:,:,14].sum(1).long()-1];hp=F.pad(h,(0,0,1,0));loc=hp[idx[:,None],i]
  return self.out(self.body(torch.cat([torch.cat([glob,self.ctx(c).tanh()],1)[:,None].expand(-1,i.shape[1],-1),loc,f],-1)))
def inputs(v,ans,mem,opts):return (seq(v),context(v,ans,mem),*encode(v,opts))
def decide(net,role,v,parent=(),ans=None,mem=None):
 opts=options(v,parent);arr=inputs(v,ans,mem or {},opts)
 with torch.no_grad():
  z=net(*(torch.from_numpy(a)[None] for a in arr))[0];pr=z[:,:3].sigmoid().numpy();delta=z[:,3:].tanh().numpy()
 if role=='ordinary':score=pr@np.array([.25,.25,.50])
 else:
  # Price of an unresolved objective rises; loss of gains is still penalized. No privileged fault labels.
  z=bits(ans[1] if ans else v);wt=np.array([1. if not z[0] else .35,1. if not z[1] else .35,.65]);score=delta@wt
  if ans and parent:
   old,new=bits(ans[0]),bits(ans[1]);heldgain=(new[:2]>old[:2])
   if heldgain.any() and not new[2]:
    # Keeping the tested clause preserves a conditional claim, not proof of composition.
    unresolved=1-new[:2];score+=delta[:,:2]@unresolved*.7
 j=int(np.argmax(score));p,(op,t)=opts[j];return dict(pg=p,op=op,pointer=t,prob=pr[j].tolist(),delta=delta[j].tolist())
def trainbatch(net,opt,rows,role):
 x,c,f,i,y,delta=[torch.from_numpy(np.stack(a)) for a in zip(*rows)];z=net(x,c,f,i)
 loss=F.binary_cross_entropy_with_logits(z[:,:,:3],y)
 if role=='rfl':
  pred=z[:,:,3:].tanh();err=(pred-delta).square();base=y-delta
  wt=1+2*(base[:,:,:2].sum(-1,keepdim=True)==0).float()
  loss=loss+(err*(1+2*delta.abs())*wt).mean()+.6*((pred-pred[:,:1])-(delta-delta[:,:1])).square().mean()
 else:loss=loss+F.binary_cross_entropy_with_logits(z[:,:,3:],y)
 opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()

