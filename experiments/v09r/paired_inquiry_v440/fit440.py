from predict440 import *
import torch
from torch import nn
from torch.nn import functional as F
MARKS=(0,60,240,480,720);SEEDS=(4401601,4401871)
def load_all():
 bag=[]
 for s in rd(W/'pairs'/'done.json')['workers']:
  f=W/'pairs'/f"block_{s['i']}.npz";assert dig(f)==s['sha']
  with np.load(f) as z:bag.append(dict(z))
 return {k:np.concatenate([r[k] for r in bag]) for k in bag[0]}
def weighting(ids):
 _,iv,c=np.unique(ids,return_inverse=True,return_counts=True);a=1/c[iv];return a/a.sum()
def scales(x,q,y,ids):
 wt=weighting(ids);mw=lambda a:np.average(a.astype('f8'),axis=0,weights=wt);xm=mw(x);qm=mw(q.mean(1));xs=np.maximum(np.sqrt(mw((x-xm)**2)),.05);qs=np.maximum(np.sqrt(mw(((q-qm)**2).mean(1))),1e-5)
 yt=mw(y.mean(1));p=yt[0];cond=y[:,:,1:3]/np.maximum(y[:,:,:1],1e-7);uc=yt[1:3]/p
 csig=np.sqrt(mw((y[:,:,:1]*(cond-uc)**2).mean(1))/p)
 std=np.sqrt(mw(((y-yt)**2).mean(1)))
 d=dict(xm=xm,xs=xs,qm=qm,qs=qs,pm=p,fac=np.maximum(uc,.0001)/np.log(2),csig=np.maximum(csig,.0001),ds=max(std[3],.00001),dm=yt[3],cs=max(std[4],.001),cm=yt[4],gs=max(std[6],.0001))
 return {k:np.asarray(v,'f4') for k,v in d.items()}
class Net(nn.Module):
 def __init__(self,n,d,sc):
  super().__init__();self.a=nn.Linear(n,36);self.b=nn.Linear(d,24);self.c=nn.Linear(60,48);self.e=nn.Linear(48,5);nn.init.normal_(self.e.weight,std=.018);nn.init.zeros_(self.e.bias);self.e.bias.data[0]=float(np.log(sc['pm']/(1-sc['pm'])))
 def forward(self,x,q):
  a=F.silu(self.a(x));b=F.silu(self.b(q));u=torch.cat((a[:,None].expand(-1,b.shape[1],-1),b),-1);return self.e(F.silu(self.c(u)))
 def dump(self):
  out={}
  for n in ('a','b','c','e'):
   fc=getattr(self,n);out[n]=fc.weight.detach().numpy().T;out[n+'b']=fc.bias.detach().numpy()
  return out
def run(m):
 torch.set_num_threads(2);torch.set_num_interop_threads(1);seed=SEEDS[m];torch.manual_seed(seed);rng=np.random.default_rng(seed);o=W/'fit';a=load_all();ids=a['id'];tr=np.flatnonzero([not dev(i) for i in ids]);dc=np.flatnonzero([dev(i) for i in ids]);tw=weighting(ids[tr]);dw=weighting(ids[dc])
 with np.load(o/'scale.npz') as f:sc=dict(f)
 tsc={k:torch.as_tensor(v) for k,v in sc.items()};x=torch.from_numpy(np.clip((a['x']-sc['xm'])/sc['xs'],-7,7));q=torch.from_numpy(np.clip((a['q']-sc['qm'])/sc['qs'],-7,7));y=torch.from_numpy(a['y']);net=Net(x.shape[1],q.shape[2],sc);opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.005)
 def actual(raw):
  p=raw[...,0].sigmoid();b=F.softplus(raw[...,1:3])*tsc['fac'];t=raw[...,3]*tsc['ds']+tsc['dm'];c=raw[...,4]*tsc['cs']+tsc['cm'];return p,b,t,c,p*(b[:,:,0]-b[:,:,1])+t
 def loss(ix):
  y0=y[ix];raw=net(x[ix],q[ix]);p,b,t,c,delta=actual(raw);freq=y0[:,:,0];cond=y0[:,:,1:3]/freq[:,:,None].clamp_min(1e-7)
  return (((delta-y0[:,:,6])/tsc['gs'])**2).mean()+.35*F.binary_cross_entropy_with_logits(raw[...,0],freq)+.40*(freq[:,:,None]/tsc['pm']*((b-cond)/tsc['csig'])**2).mean()+.45*(((t-y0[:,:,3])/tsc['ds'])**2).mean()+.12*(((c-y0[:,:,4])/tsc['cs'])**2).mean()
 def assess():
  sets=[]
  with torch.no_grad():
   for ix in np.array_split(dc,max(1,len(dc)//160)):
    p,b,t,c,d=actual(net(x[ix],q[ix]));sets.append(torch.stack((p,d),-1).numpy())
  pred=np.concatenate(sets);yy=a['y'][dc];mse=np.average(((pred[:,:,1]-yy[:,:,6])**2).mean(1),weights=dw);switch=np.average(((pred[:,:,0]-yy[:,:,0])**2).mean(1),weights=dw)
  # This root-held realized policy value is recorded, never used to select a checkpoint.
  decision=np.argmax(np.c_[np.zeros(len(dc)),pred[:,:,1]],1);g=np.c_[np.zeros(len(dc)),yy[:,:,6]][np.arange(len(dc)),decision]
  return dict(mse=float(mse),p_mse=float(switch),descriptive_policy_area=float(dw@g),purchase=float(dw@(decision!=0)))
 curve=[];st=0;clock=time.perf_counter()
 for sec in MARKS:
  while time.perf_counter()-clock<sec:
   ix=rng.choice(tr,80,replace=True,p=tw);l=loss(ix);opt.zero_grad();l.backward();opt.step();st+=1
  score=assess();name=f'head_{m}_{sec}.npz';path=o/name;assert not path.exists();mm=net.dump();np.savez(path,**mm)
  tst=dc[:3]
  with torch.no_grad():ref=actual(net(x[tst],q[tst]))[-1].numpy()
  pred=members(a['x'][tst],a['q'][tst],mm,sc);abs_err=float(abs(ref-pred[:,:,-1]).max());assert abs_err<2.e-6
  rec=dict(member=m,mark=sec,steps=st,name=name,sha=dig(path),seconds=time.perf_counter()-clock,parity_error=abs_err,**score);curve.append(rec);wr(path.with_suffix('.json'),rec)
 best=min(curve,key=lambda a:(a['mse'],a['mark']));ans=dict(seed=seed,curve=curve,selected=best);wr(o/f'finish_{m}.json',ans);return ans
def main():
 a=load_all();ids=a['id'];tr=np.array([not dev(i) for i in ids]);sc=scales(a['x'][tr],a['q'][tr],a['y'][tr],ids[tr]);o=W/'fit';o.mkdir();np.savez(o/'scale.npz',**sc);global_avg=np.average(a['y'][tr,:,-1],weights=weighting(ids[tr]),axis=0);gq=int(np.argmax(np.r_[0.,global_avg]));wr(o/'start.json',dict(utc=time.time(),pairs=dig(W/'pairs'/'done.json'),model=dig(W/'MODEL.md'),protocol=dig(W/'PROTOCOL.md'),code=dig(Path(__file__)),predict=dig(W/'predict440.py'),global_area=[0.,*global_avg.tolist()],gq=gq,stops=MARKS,seeds=SEEDS,selection='development paired delta-area MSE across all options with root weighting'));del a
 with ProcessPoolExecutor(2) as pool:res=list(pool.map(run,range(2)))
 z=dict(utc=time.time(),selected=[r['selected'] for r in res],members=res,global_query=gq,scale_sha=dig(o/'scale.npz'));wr(o/'lock.json',z);print(enc(z['selected']),flush=True)
if __name__=='__main__':main()

