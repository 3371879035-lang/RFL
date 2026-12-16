from course401 import *
import torch,json,pickle,sys,time,copy
from torch import nn
from collections import defaultdict
P=Path(__file__).resolve().parent
class PathNet(nn.Module):
 def __init__(self,x,mode):
  super().__init__();self.mode=mode;self.enc=nn.Linear(x+19,48);self.time=nn.Linear(D,20);self.att=nn.Linear(48,20);self.mix=nn.Linear(48+80,48);self.out=nn.Linear(48,3)
 def forward(self,x,q,p,seen,obs,cf,z1,z2,prior):
  if self.mode=='unread':obs=obs*0;cf=cf*0
  enc=self.enc(torch.cat([x,nn.functional.one_hot(q,6),nn.functional.one_hot(p,6),seen[:,None],obs,cf],dim=-1)).tanh();ans=[enc];query=self.att(enc)
  for z in (z1,z2):
   if self.mode!='process':z=z*0
   mask=z[:,:,-1]>0;Z=self.time(z).tanh();logit=torch.einsum('bf,btf->bt',query,Z)/(20**.5);at=logit.masked_fill(~mask,-1e4).softmax(-1)*mask;mn=(Z*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp(min=1);ans.extend([(Z*at[:,:,None]).sum(1),mn])
  y=self.out(self.mix(torch.cat(ans,dim=-1)).tanh());return torch.stack((prior+2*y[:,0].tanh(),y[:,1].sigmoid(),y[:,2].tanh()),1)
def train(r,out,wire):
 torch.set_num_threads(1);out.mkdir();t0=time.monotonic();cfg=json.loads((P/'path_contract.json').read_bytes());fs=sorted(r.glob('*.npz'));pool=defaultdict(list)
 for f in fs:
  with np.load(f) as z:
   for k in z.files:pool[k].append(z[k])
 V={k:np.concatenate(v) for k,v in pool.items()};nx=len(V['x']);assert nx==json.loads((r/'coverage.json').read_bytes())['cases'];N=32 if wire else cfg['train_steps'];B=cfg['batch'];ids=np.arange(nx);counts={};table=defaultdict(lambda:[[],[],[]])
 for i in ids:
  q=int(V['q'][i]);g=V['goal'][i];n=V['n'][i]
  for p,obs,f in [(-1,V['meta0'][i],V['one'][i]),*[(p,V['meta1'][i,p],V['second'][i,p]) for p in actions(n)]]:
   ky=key(g,n,q,p,obs);tab=table[ky];tab[0].append(V['x'][i]);tab[1].append(V['root'][i]);tab[2].append(f)
 tables={k:tuple(np.stack(a) for a in v) for k,v in table.items()}
 with (out/'reference_paths.pkl').open('xb') as f:pickle.dump(tables,f,protocol=5)
 for mode in cfg['nets']:
  rng=np.random.default_rng(cfg['seed']);torch.manual_seed(cfg['seed']);m=PathNet(V['x'].shape[-1],mode);opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr']);losses=[];qsum=0;psum=0;nsum=0
  for step in range(N):
   ix=rng.integers(0,nx,B);q=V['q'][ix];n=V['n'][ix];u=rng.random(B);p=rng.integers(0,4,B);p=np.where(p>=n,p+1,p);p=np.where(p==4,5,p);p=np.where(u<.18,q,np.where(u<.34,5,p));assert np.all(p!=n) and not (p==4).any();known=rng.integers(0,2,B).astype('f');cf=V['meta1'][ix,p]*known[:,None];z2=V['second'][ix,p]*known[:,None,None];vv=V['prior'][ix,p]
   a=[torch.from_numpy(z.astype(t,copy=False)) for z,t in zip([V['x'][ix],q,p,known,V['meta0'][ix],cf,V['one'][ix],z2,vv],['f','int64','int64','f','f','f','f','f','f'])];z=m(*a);y=torch.tensor(V['y'][ix,p],dtype=torch.float32)
   loss=(z[:,0]-y[:,0]).square().mean()+.22*nn.functional.binary_cross_entropy(z[:,1],y[:,1])+.15*(z[:,2]-y[:,2]).square().mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()));qsum+=int(ix.sum());psum+=int(p.sum());nsum+=int(known.sum())
  weights={k:v.detach().numpy() for k,v in m.state_dict().items()}
  with (out/(mode+'.npz')).open('xb') as f:np.savez(f,**weights)
  portable=PathReader(weights,mode);delta=0
  for i in range(min(B,10)):
   j=ix[i];v=portable.predict(V['x'][j],q[i],[p[i]],known[i],V['meta0'][j],cf[i],V['one'][j],z2[i],V['prior'][j]);delta=max(delta,float(np.max(np.abs(v[0]-m(*[t[i:i+1] for t in a]).detach().numpy()[0]))))
  assert delta<5e-5;counts[mode]=dict(loss_first=float(np.mean(losses[:min(100,N)])),loss_last=float(np.mean(losses[-min(100,N):])),identical_batch_check=[qsum,psum,nsum],portable_error=delta,parameters=sum(p.numel() for p in m.parameters()));print(mode,counts[mode],flush=True)
 assert len({tuple(v['identical_batch_check']) for v in counts.values()})==1
 data=dict(steps_each=N,seconds=time.monotonic()-t0,panel_count=len(fs),family_count=nx,source_panel_sourceids=sorted(set(int(f.stem.split('_')[0]) for f in fs)),tracks=np.bincount(V['track']).tolist(),n_context=V['x'].shape[-1],counts=counts);(out/'receipt.json').write_text(json.dumps(data),encoding='utf8')
if __name__=='__main__':train(P/sys.argv[1],P/sys.argv[2],'--wire' in sys.argv)
