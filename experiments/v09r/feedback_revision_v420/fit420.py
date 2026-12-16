from source420 import *
from actor420 import inputs,params_forward,mix,marginal,VAL,FOLD
import torch
from torch import nn
torch.set_num_threads(3)
def data(wire):
 M=oldactor(False);C=learned(False);blocks=[];sources=[];maxerr=0.;ids={'new':set(),'archive':set()}
 feeds=[(P20/'wire_practice','new')] if wire else [(V19/'practice1','archive'),(P20/'practice1','new')]
 for folder,tag in feeds:
  for source in read(folder/'audit.json')['workers']:
   i=source['i'];f=folder/f'data_{i}.npz';assert sha(f)==source['sha'];sources.append(dict(tag=tag,i=i,sha=source['sha']))
   with np.load(f) as z:
    sel=np.arange(len(z['id'])) if tag=='new' else np.flatnonzero(z['window']%5!=4);ids[tag].update(int(k) for k in z['id'][sel])
    for a in range(0,len(sel),192):
     ii=sel[a:a+192];n=len(ii);I=np.arange(n);r=z['root'][ii];px=z['px'][ii];st=z['stats'][ii];s=z['first'][ii];o=z['receipt'][ii];inc=z['inc'][ii];ctx=context(M,r,px,st,inc)
     if tag=='new':j=z['ask'][ii];O=z['O'][ii]
     else:
      j=np.array([int(question(M,C,r[b],px[b],st[b],int(inc[b]),int(s[b]),int(o[b]))[0][0]) for b in I]);O=np.take_along_axis(z['O'][ii],j[:,None,None],axis=2)[:,:,0]
     dd=inputs(ctx,inc,s,o,j);Y=np.take_along_axis(z['Y'][ii],dd['order'][:,None,:],axis=2);freq=(O[:,:,None]==np.arange(8)).mean(1);ef=(Y[:,:,:,None]==VAL).mean(1);assert np.allclose(freq.sum(-1),1) and np.allclose(ef.sum(-1),1)
     # Verify independently that the unmodified conditional tensor corresponds to the real frozen readout.
     old=views(ctx[1],ctx[2],inc,[(s,o)]);VV=old['vv'][I,j];ordered=np.take_along_axis(VV,dd['order'][:,None,:],axis=2);maxerr=max(maxerr,float(np.max(abs(ordered-(dd['c0']@VAL)))));blocks.append(dict(X=dd['X'],m0=dd['m0'],c0=dd['c0'],f=freq,ef=ef,fund=z['fund'][ii],inc=inc,w=z['window'][ii],new=np.full(n,tag=='new'),s=s,j=j,O=o,src=np.full(n,i)))
 d={n:np.concatenate([b[n] for b in blocks]) for n in blocks[0]};assert not ids['new'].intersection(ids['archive']) and maxerr<1e-6
 return d,sources,maxerr
def fitted_stats(d,ix,p,c):
 f=d['f'][ix];em=d['ef'][ix];mu=em@VAL;m=c@VAL;m0=marginal(p,c)@VAL;weight=f[:,:,None];post=float(np.mean(((m-mu[:,None])**2*weight).sum(1)));pre=float(np.mean((m0-mu)**2));nll=float(np.mean((-np.log(np.maximum(c,1e-30))*em[:,None]*weight[:,:,:,None]).sum((1,3))));prn=float(np.mean((-np.log(np.maximum(p,1e-30))*f).sum(1)));return dict(n=len(ix),mse=post,pre_mse=pre,read_gain=pre-post,conditional_cross_entropy=nll,observation_cross_entropy=prn)
class Net(nn.Module):
 def __init__(self,d):
  super().__init__();self.a=nn.Linear(d,80);self.b=nn.Linear(80,48);self.c=nn.Linear(48,98)
  with torch.no_grad():self.c.weight.mul_(.04);self.c.bias.zero_()
 def forward(self,x,m0,c0):
  v=self.c(self.b(self.a(x).tanh()).tanh());off=v[:,18:].reshape(-1,8,2,5);off=off-(m0[:,:,None,None]*off).sum(1,keepdim=True);p=torch.log_softmax(m0.clamp_min(1e-30).log()+v[:,:8],dim=-1);c=torch.log_softmax(c0.clamp_min(1e-30).log()+v[:,8:18].reshape(-1,1,2,5)+off,dim=-1);return p,c
 def save(self,path,m,sc):
  ds=dict(m=m.astype('float32'),scale=sc.astype('float32'))
  for n in ('a','b','c'):
   v=getattr(self,n);ds[n+'w']=v.weight.detach().numpy().T;ds[n+'b']=v.bias.detach().numpy()
  with path.open('xb') as f:np.savez_compressed(f,**ds)
def get(d,idx):return {k:d[k][idx] for k in ('X','m0','c0')}
def train(o,d,tr,va,weights,mean,sc,seed,wire):
 torch.manual_seed(420997+2521*seed);rg=np.random.default_rng(420529+3761*seed);net=Net(len(mean));opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.006)
 arr=[torch.tensor(a,dtype=torch.float32) for a in ((d['X']-mean)/sc,d['m0'],d['c0'],d['f'],d['ef'],weights)];vals=torch.tensor(VAL,dtype=torch.float32);cuts=[1,2] if wire else [3,9,18,36];sn=[];updates=0
 for e in range(1,max(cuts)+1):
  ix=rg.permutation(tr);total=0.
  for a in range(0,len(ix),160):
   b=ix[a:a+160];x,m0,c0,f,ef,wt=[z[b] for z in arr];lp,lc=net(x,m0,c0);v=lc.exp()@vals;target=ef@vals;me=((v-target[:,None])**2*f[:,:,None]).sum(1).mean(1);nll=-(lc*ef[:,None]*f[:,:,None,None]).sum((1,3)).mean(1);loss=.35*(-lp*f).sum(1)+nll+4*me;l=(loss*wt).sum()/wt.sum();opt.zero_grad();l.backward();opt.param_groups[0]['lr']=.00013+.0010*(1+np.cos(np.pi*(e-1+a/len(ix))/max(cuts)))/2;opt.step();updates+=1;total+=l.item()*len(b)
  if e in cuts:
   fn=o/f'net_{seed}_epoch{e}.npz';net.save(fn,mean,sc);zp=dict(np.load(fn));v=get(d,va);po,c=params_forward(v,zp);result=fitted_stats(d,va,po,c);result.update(epoch=e,path=fn.name,sha=sha(fn),training_objective=total/len(ix));sn.append(result);print(seed,e,result['mse'],result['read_gain'],flush=True)
 best=min(sn,key=lambda r:r['mse']);return dict(seed=seed,params=sum(t.numel() for t in net.parameters()),updates=updates,snapshots=sn,best=best)
def kappa_baseline(d,va):
 m=d['m0'][va];p=marginal(m,d['c0'][va]);grid=[]
 for k in (.25,.5,1,2,4,8,16,32,64):
  c=np.broadcast_to(p[:,None],(len(va),8,2,5)).copy();c[:,:,0,:]=(p[:,None,0,:]*k+FOLD[None])/(k+1);v=fitted_stats(d,va,m,c);v.update(kappa=k);grid.append(v)
 return grid,min(grid,key=lambda v:v['mse'])
def main(wire):
 o=P20/('wire_fit' if wire else 'fit1');o.mkdir();st=time.monotonic();d,src,err=data(wire);N=len(d['X']);i=np.arange(N);tr=i if wire else i[d['w']%5!=4];va=i if wire else i[(d['w']%5==4)&(d['fund']>0)&d['new']];wt=np.where(d['fund']>0,1.,.25);m=np.average(d['X'][tr],weights=wt[tr],axis=0);sc=np.maximum(.04,np.sqrt(np.average((d['X'][tr]-m)**2,weights=wt[tr],axis=0)));dump(o/'start.json',dict(wire=wire,data=src,versions={k:sha(P20/k) for k in ('PROTOCOL.md','MODEL.md','actor420.py','fit420.py')},train=len(tr),held=len(va),anchor_error=err));pre=time.monotonic();grid,ck=kappa_baseline(d,va);runs=[train(o,d,tr,va,wt,m,sc,seed,wire) for seed in (0,1)];ww=[dict(np.load(o/r['best']['path'])) for r in runs];z=get(d,va);p,c=mix(z,ww);m0=d['m0'][va];c0=d['c0'][va];nn=fitted_stats(d,va,p,c)
 dump(o/'exit.json',dict(complete=True,wire=wire,wall=time.monotonic()-st,fit_seconds=time.monotonic()-pre,train=len(tr),train_new=int(d['new'][tr].sum()),train_archive=int((~d['new'][tr]).sum()),train_funded=int(d['fund'][tr].sum()),validation=len(va),validation_open=int((d['inc'][va]==0).sum()),validation_supported=int(d['inc'][va].sum()),anchor_error=err,runs=runs,ensemble=nn,old=fitted_stats(d,va,m0,c0),conjugate=ck,kappa_grid=grid));print('held',nn)
if __name__=='__main__':main(sys.argv[1]=='wire')

