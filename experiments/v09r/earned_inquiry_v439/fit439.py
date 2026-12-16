from memory439 import *
import torch
from torch import nn
import torch.nn.functional as F
KAP=4.;BATCH=80;STOPS=(0,60,240,600,720);SEEDS=(4391567,4392467)
class Emb(nn.Module):
 def __init__(self,n):super().__init__();self.w=nn.Linear(n,64);self.v=nn.Linear(64,32);self.raw=nn.Parameter(torch.tensor(1.6))
 def forward(self,z):return F.normalize(self.v(F.silu(self.w(z))),dim=-1)
 def temperature(self):return F.softplus(self.raw)*4
def sample(gen,ix,cap,B):
 root,positions=cap;rg=gen
 roots=rg.integers(len(root),size=B);base=np.array([ix[positions[j][rg.integers(len(positions[j]))]] for j in roots]);r=rg.integers(8,size=B);d=rg.integers(12,size=B);iswhole=rg.random(B)<.45;d[iswhole]=LOCAL+rg.integers(3,size=iswhole.sum());v=rg.integers(3,size=B);v=np.where(iswhole&(rg.random(B)<.5),d-LOCAL,v)
 a=rg.integers(40,size=B);b=(a+rg.integers(1,40,size=B))%40;c=(a+rg.integers(1,39,size=B))%40;c=(c+((c-a)%40>=(b-a)%40))%40
 assert np.all((a!=b)&(a!=c)&(b!=c))
 return tuple(torch.as_tensor(z,dtype=torch.long) for z in (base,r,d,v,a,b,c,(rg.random(B)>.28).astype(int)))
def main_one(m):
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(SEEDS[m]);rg=np.random.default_rng(SEEDS[m]);out=H/'fit';start=time.perf_counter()
 tens=lambda n,dt:torch.from_numpy(np.array(ar(n))).to(dt)
 x=tens('x',torch.float32);r=tens('r',torch.float32);don=torch.cat((tens('don',torch.float32),tens('rs',torch.float32),torch.ones(len(ar('tr')),1)),1);nb=tens('near',torch.long);freq=tens('freq',torch.float32);z=tens('z',torch.long);first=tens('y',torch.long);v0=tens('v',torch.long)-1
 tr=np.array(ar('tr'));dev=np.array(ar('dev'));ids=np.asarray(ar('id'));net=Emb(don.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.002)
 def cap(ia):
  u,iv=np.unique(ids[ia],return_inverse=True);oo=np.argsort(iv);parts=np.split(oo,np.cumsum(np.bincount(iv))[:-1]);return u,parts
 tc,dc=cap(tr),cap(dev);dr=np.random.default_rng(4390008);validation=[sample(dr,dev,dc,BATCH) for _ in range(96)]
 def loss(batch):
  i,ex,j,v,a,b,c,on=batch;ns=nb[i];ob=r[i,ex]*on[:,None];u=net(torch.cat((x[i],ob,on[:,None].float()),1));dd=net(don[ns]);w=torch.softmax(net.temperature()*(dd*u[:,None,:]).sum(-1),dim=1);iz=z[i,a,j];yy=z[i,b,LOCAL+v];uu=z[i,c,LOCAL+v];com=first[i,ex];qv=j-LOCAL
  prior=lambda q,yy:freq[ns,q[:,None],yy[:,None]]
  def rt(prob,match,out_,token):return (KAP*prob+(match&(token==out_)).float()[:,None])/(KAP+match.float()[:,None])
  m0=(v0[i]==v)&on.bool();mc=(v0[i]==qv)&on.bool();p=prior(j,iz);p=torch.where((qv>=0)[:,None],rt(p,mc,iz,com),p)
  same=(qv==v);n=m0.float()+same.float();post=lambda yy_:(KAP*prior(LOCAL+v,yy_)+((com==yy_)&m0).float()[:,None]+((iz==yy_)&same).float()[:,None])
  pc=post(yy)/(KAP+n[:,None]);pu=(post(uu)+(yy==uu).float()[:,None])/(KAP+n[:,None]+1)
  s1=(w*p).sum(1);s2=(w*p*pc).sum(1);s3=(w*p*pc*pu).sum(1);ls=torch.stack((-s1.clamp_min(1e-15).log(),-(s2/s1.clamp_min(1e-15)).clamp_min(1e-15).log(),-(s3/s2.clamp_min(1e-15)).clamp_min(1e-15).log())).mean(1)
  return ls
 def test():
  with torch.no_grad():l=torch.stack([loss(v) for v in validation]).mean(0)
  return list(map(float,l))
 log=[];st=0
 for sec in STOPS:
  while time.perf_counter()-start<sec:
   L=loss(sample(rg,tr,tc,BATCH));scalar=.35*L[0]+.5*L[1]+L[2];opt.zero_grad();scalar.backward();opt.step();st+=1
  val=test();score=.35*val[0]+.5*val[1]+val[2];p=out/f'member{m}_{sec}.npz';assert not p.exists()
  np.savez(p,W=net.w.weight.detach().numpy().T,b=net.w.bias.detach().numpy(),W2=net.v.weight.detach().numpy().T,b2=net.v.bias.detach().numpy(),temp=net.temperature().detach().numpy());rec=dict(mark=sec,steps=st,loss=val,score=score,file=p.name,sha=dig(p),seconds=time.perf_counter()-start);log.append(rec);wr(out/f'member{m}_{sec}.json',rec)
 best=min(log,key=lambda q:q['score']);zout=dict(member=m,seed=SEEDS[m],curve=log,best=best);wr(out/f'member{m}.json',zout);return zout
if __name__=='__main__':
 out=H/'fit';out.mkdir();wr(out/'start.json',dict(utc=time.time(),code=dig(Path(__file__)),protocol=dig(H/'PROTOCOL.md'),arrays=dig(H/'arrays'/'ready.json'),stops=STOPS,checkpoint_rule='minimum held-root .35 optional NLL + .5 confirmation NLL + future repeat NLL'))
 with ProcessPoolExecutor(2) as pp:res=list(pp.map(main_one,range(2)))
 wr(out/'lock.json',dict(utc=time.time(),members=res,k=KAP,arrays=dig(H/'arrays'/'ready.json'),public_observation_times=LAG));print([r['best'] for r in res],flush=True)

