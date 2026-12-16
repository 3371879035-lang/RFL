"""Shared temporal encoder. Torch for fitting only, NumPy inference for lightweight native workers."""
from features474 import *
def dataset(rows):
 E=[];A=[];X=[];Y=[];pairs=[]
 for z in rows:
  y=np.array(z['targets']);probs=y.mean(0);n=z['n']
  for a in (None,{'summary':z['receipt']['summary']},z['receipt']):
   off=len(E)
   for j,ds in enumerate(z['ds'][:len(z['ds']) if a and 'seq' in a else n]):
    e,f,x=views(z['entry'],a,ds);E.append(e);A.append(f);X.append(x)
    fail=y[:,j,2]<.5;dur=y[fail,j,3].mean() if fail.any() else .5
    # support target = program is active and its realized escape result is consistent across tapes
    Y.append([*probs[j,:3],dur,fail.mean(),*list(probs[j,:3]-probs[0,:3]),probs[j,4]*(1-2*y[:,j,2].var()),probs[j,3]])
    for k in range(j):pairs.append((off+j,off+k))
 return [np.asarray(m,'f') for m in (E,A,X,Y)],np.asarray(pairs)
def train(rows,tag='short',updates=1500):
 import torch,copy
 import torch.nn as nn
 import torch.nn.functional as F
 torch.set_num_threads(1);torch.manual_seed(474)
 arrays,pairs=dataset(rows);E,A,X,Y=map(torch.tensor,arrays)
 class Net(nn.Module):
  def __init__(self):
   super().__init__();self.enc=nn.GRU(E.shape[-1],32,batch_first=True);self.query=nn.Linear(X.shape[1],32);self.trunk=nn.Linear(X.shape[1]+64,64);self.event=nn.Linear(64,7);self.propose=nn.Linear(64,1);self.support=nn.Linear(64,1)
  def forward(self,e,a,x):
   v=self.query(x)
   def attend(z):
    h=self.enc(z)[0];p=(h*v[:,None,:]).sum(-1).softmax(1);return (h*p[:,:,None]).sum(1)
   h=torch.tanh(self.trunk(torch.cat([attend(e),attend(a)*x[:,9:10],x],1)))
   return torch.cat([self.event(h),self.propose(h),self.support(h)],1)
 net=Net();nets=[net,copy.deepcopy(net)];optim=[torch.optim.AdamW(n.parameters(),lr=.0015) for n in nets];rng=np.random.default_rng(474);ts=time.time_ns()
 for step in range(updates):
  part=pairs[rng.integers(len(pairs),size=56)];ix=np.r_[part[:,0],part[:,1],rng.integers(len(Y),size=32)];y=Y[ix]
  for role,(model,opt) in enumerate(zip(nets,optim)):
   out=model(E[ix],A[ix],X[ix]);p=out.sigmoid();loss=F.binary_cross_entropy_with_logits(out[:,:3],y[:,:3])+((p[:,3]-y[:,3]).square()*y[:,4]).mean()+.4*F.binary_cross_entropy_with_logits(out[:,8],y[:,8])
   utility=y[:,:3]@torch.tensor([.12,.08,.8])
   if not role:
    loss+=F.mse_loss(out[:,4:7].tanh(),y[:,5:8]);delta=utility[:56]-utility[56:112];rank=out[:56,7]-out[56:112,7];loss+=(F.softplus(-delta.sign()*rank)*delta.abs()).mean()
    loss+=.75*F.mse_loss(p[:56,:3]-p[56:112,:3],y[:56,:3]-y[56:112,:3])
   else:loss+=F.binary_cross_entropy_with_logits(out[:,4:7],y[:,:3])+F.binary_cross_entropy_with_logits(out[:,7],utility)
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2);opt.step()
 checks=[]
 for net,name in zip(nets,('rfl','ordinary')):
  path=D/(tag+'_'+name+'.npz');assert not path.exists()
  np.savez(path,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
  pred=forward(name,*arrays[:3],tag=tag,limit=32)[0];truth=net(E[:32],A[:32],X[:32]).detach().numpy();err=float(np.abs(pred-truth).max());assert err<1e-4;checks.append(err)
 put(tag+'_fit.json',dict(start=ts,end=time.time_ns(),updates=updates,parameters=sum(p.numel() for p in net.parameters()),roots=len(rows),physical=sum(z['steps'] for z in rows),ranking_pairs=len(pairs),inference_max_error=checks))
@functools.lru_cache(None)
def params(tag,role):return dict(np.load(D/(tag+'_'+role+'.npz')))
def sig(x):return 1/(1+np.exp(-np.clip(x,-35,35)))
def forward(role,e,a,x,tag='short',limit=None):
 e,a,x=[np.asarray(t[:limit],'f') for t in (e,a,x)];P=params(tag,role)
 def lin(x,k):return x@P[k+'.weight'].T+P[k+'.bias']
 v=lin(x,'query')
 def attend(s):
  h=np.zeros_like(v);out=[];mat=s@P['enc.weight_ih_l0'].T+P['enc.bias_ih_l0']
  for k in range(8):
   u=mat[:,k];l=h@P['enc.weight_hh_l0'].T+P['enc.bias_hh_l0'];g=sig(u[:,:64]+l[:,:64]);n=np.tanh(u[:,64:]+g[:,:32]*l[:,64:]);h=n+g[:,32:]*(h-n);out.append(h)
  h=np.stack(out,1);w=(h*v[:,None,:]).sum(-1);w=np.exp(w-w.max(1,keepdims=True));w/=w.sum(1,keepdims=True);return (h*w[:,:,None]).sum(1),w
 h,u=attend(e);hh,w=attend(a);z=np.tanh(lin(np.c_[h,hh*x[:,9:10],x],'trunk'))
 return np.c_[lin(z,'event'),lin(z,'propose'),lin(z,'support')],u,w
def evaluate(role,v,e,a,qs):
 l=[views(e,a,descriptor(v,q)) for q in qs];o,u,w=forward(role,*[np.stack(x) for x in zip(*l)])
 p=sig(o);delta=np.tanh(o[:,4:7]) if role=='rfl' else p[:,:3]-p[0,:3]
 return dict(prob=p[:,:3],dur=p[:,3],delta=delta,support=p[:,8],score=p[:,7],pointer=w if a and 'seq' in a else u)
if __name__=='__main__':train(read('short_samples.json'))

