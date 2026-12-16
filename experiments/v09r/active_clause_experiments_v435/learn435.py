from env435 import HOME,rd,wr,digest,DECODE
from pathlib import Path
import numpy as np,torch,hashlib,time
from torch import nn
torch.set_num_threads(2);torch.set_num_interop_threads(1)
K=16;NZ=108
def mask():
 a=np.ones((4,9,12),bool);a[:,(0,8),:]=False
 for d in range(4):
  for y in range(9):
   for m in range(12):
    if (m//3==0 and (y!=4 or m%3!=1)) or (d//2==1 and m%3!=1):a[d,y,m]=False
 return a
def getdata():
 o=HOME/'experience';rr=rd(o/'done.json');arr=[]
 for r in rr['workers']:
  p=o/f"part_{r['i']}.npz";assert digest(p)==r['sha']
  with np.load(p) as v:arr.append(dict(v))
 d={k:np.concatenate([a[k] for a in arr]) for k in arr[0]};ids,idx=np.unique(d['ids'],return_index=True);d={k:v[idx] for k,v in d.items()};assert np.all(mask().reshape(4,-1)[np.arange(4),d['z']])
 folds=np.array([int.from_bytes(hashlib.blake2s(str(int(i)).encode(),digest_size=4).digest(),'little')%5 for i in ids]);return d,folds,len(idx),sum(len(a['ids']) for a in arr)
class Draw:
 def __init__(self,d,rows,seed):self.rows=np.flatnonzero(rows);self.d=d;self.r=np.random.default_rng(seed)
 def draw(self,B):
  d=self.d;r=self.r;ii=r.choice(self.rows,B);T=np.argpartition(r.random((B,24)),9,axis=1)[:,:10];j=r.integers(4,size=B);v=r.integers(3,size=B);other=r.integers(3,size=B);z=d['z'][ii,T[:,0],j];c=d['c'][ii,T[:,1],v];w=d['c'][ii,T[:,0],other];ef=d['z'][ii[:,None],T[:,2:]]//12!=4;h=ef.any(1).reshape(-1,2,2)@np.array((1,2));ft=d['c'][ii[:,None],T[:,2:]];assert h.shape==(B,2)
  return tuple(torch.from_numpy(a) for a in (d['x'][ii],j,z.astype('i8'),v,c.astype('i8'),other,w.astype('i8'),h,ft.astype('i8')))
class Net(nn.Module):
 def __init__(self,mu,sd):
  super().__init__();self.fc=nn.Sequential(nn.Linear(len(mu),96),nn.Tanh(),nn.Linear(96,48),nn.Tanh(),nn.Linear(48,K));self.z=nn.Parameter(torch.randn(K,4,9,12)*.32);self.c=nn.Parameter(torch.randn(K,3,9)*.33);self.h=nn.Parameter(torch.randn(K,2,4)*.33)
  self.register_buffer('mu',torch.from_numpy(mu));self.register_buffer('sd',torch.from_numpy(sd));self.register_buffer('okz',torch.from_numpy(mask()));self.register_buffer('okc',torch.tensor([False,True,True,True,True,True,True,True,False]))
 def tables(self):
  L=self.z.masked_fill(~self.okz,-1e9).flatten(2).softmax(-1);C=self.c.masked_fill(~self.okc,-1e9).softmax(-1);H=self.h.softmax(-1);return L,C,H
 def loss(self,data):
  x,dd,z,v,c,u,c0,h,f=data;L,C,H=self.tables();b=len(x);ix=torch.arange(b);lp=lambda x:x.clamp_min(1e-25).log()
  w=self.fc((x-self.mu)/self.sd).softmax(1);lik=L[:,dd,z].T;ly=L.view(K,4,9,12).sum(-1)[:,dd,z//12].T;lc=C[:,v,c].T;lfirst=C[:,u,c0].T;norm=lambda a:a/a.sum(1,keepdim=True)
  wd=norm(w*lik);wt=norm(w*ly);wa=norm(w*lfirst);wc=norm(wd*lc);wo=norm(wa*lc)
  targets=nn.functional.one_hot(f,9).float().mean(1)
  def future(w):
   pred=(w@H.flatten(1)).view(b,2,4);pc=(w@C.flatten(1)).view(b,3,9);return -lp(pred.gather(-1,h[:,:,None])).mean()-(targets*lp(pc)).sum(-1).mean()
  future_loss=sum(map(future,(w,wd,wt,wc,wo)))/5
  hlik=H[:,dd//2,h[ix,dd//2]].T;wH=norm(w*hlik);obs=-lp((w*lik).sum(1)).mean();contrast=-lp((wH*lik).sum(1)).mean();confirm=-lp((wd*lc).sum(1)).mean()
  proper=future_loss+.3*contrast+.15*(obs+confirm)
  return proper
 def export(self,f):
  n=lambda t:t.detach().cpu().numpy();L,C,H=self.tables();a=dict(L=n(L),C=n(C),H=n(H),mu=n(self.mu),sd=n(self.sd))
  for i,j in enumerate((0,2,4)):a['W'+str(i)]=n(self.fc[j].weight).T;a['b'+str(i)]=n(self.fc[j].bias)
  np.savez_compressed(f,**a)
def main():
 import argparse
 pa=argparse.ArgumentParser();pa.add_argument('--wait',action='store_true');args=pa.parse_args()
 while args.wait and not (HOME/'experience'/'done.json').exists():time.sleep(3)
 d,fold,roots,records=getdata();o=HOME/'fit';o.mkdir();tr=Draw(d,fold!=0,435101);dev=Draw(d,fold==0,435919);fixed=[dev.draw(128) for _ in range(18)];xx=d['x'][fold!=0];mu=xx.mean(0);sd=xx.std(0).clip(.15);np.savez_compressed(o/'ids.npz',train=d['ids'][fold!=0],dev=d['ids'][fold==0]);wr(o/'start.json',dict(roots=roots,records=records,train=len(xx),dev=int((fold==0).sum()),duration='2 x 900 seconds CPU optimization',protocol=digest(HOME/'PROTOCOL.md'),code=digest(Path(__file__)),data=digest(HOME/'experience'/'done.json')))
 rows=[];selected=[];tic=time.monotonic()
 for rep,seed in enumerate((435191,435193)):
  torch.manual_seed(seed);tr.r=np.random.default_rng(seed);m=Net(mu,sd);opt=torch.optim.AdamW(m.parameters(),lr=.00075,weight_decay=.001)
  def val():
   with torch.no_grad():return float(np.mean([m.loss(b).item() for b in fixed]))
  initial=val();active=0;steps=0;rs=[]
  for stop in (60,300,900):
   t=time.monotonic();remain=stop-active
   while time.monotonic()-t<remain:
    loss=m.loss(tr.draw(128));opt.zero_grad(set_to_none=True);loss.backward();opt.step();steps+=1
   active+=time.monotonic()-t;f=o/f'net_{rep}_{stop}.npz';m.export(f);v=dict(rep=rep,limit=stop,steps=steps,active=active,dev=val(),initial=initial,file=f.name,sha=digest(f));wr(o/f'ck_{rep}_{stop}.json',v);rs.append(v);print(v,flush=True)
  rows.extend(rs);selected.append(min(rs,key=lambda q:q['dev']))
 wr(o/'done.json',dict(complete=True,rows=rows,selected=selected,steps=sum(v['steps'] for v in rows if v['limit']==900),active=sum(v['active'] for v in rows if v['limit']==900),wall=time.monotonic()-tic,parameters=sum(p.numel() for p in m.parameters())))
if __name__=='__main__':main()

