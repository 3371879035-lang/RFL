from net430 import *
import torch, json,hashlib,time
from torch import nn
import torch.nn.functional as fn
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p,obj):
 with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False)
def main():
 f=P30/'fit';f.mkdir();o=P30/'practice';src=json.loads((o/'done.json').read_bytes());assert src['complete'];rs=[]
 for a in src['workers']:
  if a['group']!='R':continue
  file=o/f"R_{a['i']}.npz";assert sh(file)==a['sha']
  with np.load(file) as z:rs.append(dict(z))
 data={k:np.concatenate([r[k] for r in rs]) for k in rs[0]};ids,first=np.unique(data['ids'],return_index=True);assert len(ids)==src['counts']['R'];D={k:v[first] for k,v in data.items()};E=D['E'];mu=E.mean(0);scale=E.std(0).clip(.01);E=(E-mu)/scale
 torch.manual_seed(43017);torch.set_num_threads(4);rng=np.random.default_rng(43017);r,t,q,d=np.indices((len(E),8,2,2)).reshape(4,-1);target=np.ascontiguousarray(D['M'][r,t,np.where(d==0,q,1-q)]);k=D['K'][r,q].astype(int);cw=len(k)/(3*np.bincount(k,minlength=3));sw=torch.from_numpy(cw[k].astype('float32'));Y=torch.from_numpy(target.astype('int64'));z8=D['Z'][r,t,np.where(d==0,q,1-q)];g=D['goal'][r]
 net=nn.Sequential(nn.Linear(E.shape[1]+34,96),nn.ReLU(),nn.Linear(96,96),nn.ReLU(),nn.Linear(96,96));opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001);curve=[];clock=time.monotonic()
 for ep in range(16):
  s=(t+1+ep%7)%8;raw9=D['Z'][r,s,q];show=((r+q+d+t+ep)%2!=0);z9=np.where(show,raw9,80)
  x=torch.from_numpy(design(E[r],g,q,d,z8,z9,k));total=0.
  for ix in np.array_split(rng.permutation(len(r)),(len(r)+511)//512):
   pi=torch.from_numpy(ix);a=net(x[pi]).view(-1,24,4);loss=(fn.cross_entropy(a.transpose(1,2),Y[pi],reduction='none').mean(1)*sw[pi]).mean();opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach())*len(pi)
  curve.append(total/len(r));print(ep+1,curve[-1],flush=True)
 W=dict(mu=mu,scale=scale)
 for j,h in enumerate((net[0],net[2],net[4]),1):W['W'+str(j)]=h.weight.detach().numpy().T;W['b'+str(j)]=h.bias.detach().numpy()
 p=f/'network.npz';np.savez_compressed(p,**W);impl=Net(p);a=impl.run(x[:48].numpy());truth=net(x[:48]).detach().reshape(-1,24,4).softmax(-1).numpy();error=float(np.abs(a-truth).max());assert error<1e-5
 js(f/'network.json',dict(complete=True,arch='Linear58-96-ReLU-96-ReLU-24x4; hypothetical K one-hot',parameters=sum(p.numel() for p in net.parameters()),epochs=16,root_count=len(ids),rows_per_epoch=len(r),conditional_class_counts=np.bincount(k).tolist(),seconds=time.monotonic()-clock,curve=curve,sha=sh(p),numpy_export_max_abs=error,practice=sh(o/'done.json'),code={n:sh(P30/n) for n in ('net430.py','train430.py','feature430.py','PROTOCOL.md','MODEL.md')}))
if __name__=='__main__':main()
