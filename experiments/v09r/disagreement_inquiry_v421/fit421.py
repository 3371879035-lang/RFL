from source421 import P,V20,read,sha,dump,np,time,sys,oldactor,context
from exam420 import loader
from actor421 import prep,merge,components,D,FOLD,VAL,DU
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3)
def dataset(folder):
 M=oldactor(False);reader=loader(False);bb=[];src=[]
 for a in read(folder/'audit.json')['workers']:
  name=folder/f"data_{a['i']}.npz";assert sha(name)==a['sha'];src.append(dict(i=a['i'],sha=a['sha']))
  with np.load(name) as z:
   for off in range(0,len(z['id']),192):
    sl=slice(off,off+192);r=z['root'][sl];px=z['px'][sl];st=z['stats'][sl];inc=z['inc'][sl];s=z['first'][sl];o=z['receipt'][sl];ctx=context(M,r,px,st,inc);d=prep(ctx,r,px,st,inc,s,o,reader)
    cc=d['cnt'].copy();cc[np.arange(len(s)),s,D[o]]-=1;assert np.array_equal(cc.sum(-1),st[:,:,0]) and np.array_equal(cc@VAL,st[:,:,1]);obs=z['O'][sl].transpose(0,2,1);f=np.eye(8)[obs].mean(2);Y=z['Y'][sl].mean(1);bb.append({**d,'f':f,'y':Y,'win':z['window'][sl],'fund':z['fund'][sl],'id':z['id'][sl],'source':np.full(len(s),a['i'])})
 return {k:np.concatenate([b[k] for b in bb]) for k in bb[0]},src
def subset(d,ix):return {k:v[ix] for k,v in d.items()}
def measured(d,p,post):
 f=d['f'];y=d['y'];err=float(((post-y[:,None,None,:])**2*f[:,:,:,None]).sum(2).mean());brier=float((((p-f)@FOLD)**2).sum(-1).mean());return dict(objective=err+.2*brier,future_mse=err,receipt_brier_excess=brier)
class Net(nn.Module):
 def __init__(self,n):
  super().__init__();self.a=nn.Linear(n,32);self.output=nn.Linear(32,1);self.logalpha=nn.Parameter(torch.tensor(.54));nn.init.normal_(self.output.weight,std=.02);nn.init.zeros_(self.output.bias)
 def params_np(self,mean,scale,b):
  return dict(a=self.a.weight.detach().numpy().T,ab=self.a.bias.detach().numpy(),b=self.output.weight.detach().numpy().T,bb=self.output.bias.detach().numpy(),alpha=F.softplus(self.logalpha).detach().numpy(),m=mean,scale=scale,base=b)
def train(folder,i,d,tt,ix,va,mean,sc,base,wire):
 torch.manual_seed(42174499+i*197);gen=np.random.default_rng(4210741+i*1753);net=Net(len(mean));opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.001);steps=0;reports=[];bestv=np.inf
 to=lambda a:torch.as_tensor(a,dtype=torch.float32);du=to(DU.reshape(1,1,8,1));sg=torch.tensor(D);one=torch.eye(2)[None,:,None,:];v=to(VAL);fo=to(FOLD)
 cuts=[1,2] if wire else [3,9,18,36]
 for ep in range(1,max(cuts)+1):
  order=gen.permutation(ix)
  for pos in range(0,len(order),128):
   ids=order[pos:pos+128];x,h,h5,H,counts,b,f,Y,weight=[a[ids] for a in tt];g=net.output(net.a(x).tanh()).sigmoid().reshape(-1,1,1);c=counts+F.softplus(net.logalpha)*b;num=c@v;n=c.sum(-1);l=c/n[:,:,None];l8=h*l[:,:,sg]/h5[:,:,sg].clamp_min(1e-25);p=g*l8+(1-g)*h
   wl=(g*l8/p.clamp_min(1e-25))[:,:,:,None];L=(num[:,None,None,:]+one*du)/(n[:,None,None,:]+one);pred=wl*L+(1-wl)*H
   err=(((pred-Y[:,None,None,:])**2)*f[:,:,:,None]).sum(2).mean((1,2));loss=err+.2*(((p-f)@fo)**2).sum(-1).mean(1);loss=(weight*loss).sum()/weight.sum()
   opt.zero_grad();loss.backward();opt.param_groups[0]['lr']=.00018+.00145*(1+np.cos(np.pi*((ep-1)+pos/len(ix))/max(cuts)))/2;opt.step();steps+=1
  if ep in cuts:
   w=net.params_np(mean,sc,base);z=components(va,w);r=measured(va,z['p'],z['post']);r.update(epoch=ep,alpha=float(w['alpha']),mean_local=float(z['g'].mean()));reports.append(r)
   if r['objective']<bestv:
    bestv=r['objective'];best=dict(r);fn=folder/f'g_{i}_e{ep}.npz';np.savez_compressed(fn,**w);best.update(file=fn.name,sha=sha(fn))
   print(i,r,flush=True)
 return dict(updates=steps,params=sum(p.numel() for p in net.parameters()),snapshots=reports,best=best)
def fitted(f):
 e=read(f/'exit.json');assert e['complete'];out=[]
 for n in e['runs']:
  fn=f/n['best']['file'];assert sha(fn)==n['best']['sha'];out.append(dict(np.load(fn)))
 return out
def main(wire):
 src=P/('wire_practice' if wire else 'practice1');out=P/('wire_fit' if wire else 'fit1');out.mkdir();time0=time.monotonic();d,srcs=dataset(src);k=np.arange(len(d['id']));ix=k if wire else k[d['win']%5!=4];ids=k if wire else k[(d['win']%5==4)&(d['fund']>0)];va=subset(d,ids);wt=np.where(d['fund'],1.,.25);s=d['s'];f5=d['f']@FOLD;I=np.arange(len(s));fcan=f5[I[:,None],np.stack((s,1-s),1)];base=(fcan[ix]*wt[ix,None,None]).sum(0)+.5;base/=base.sum(-1,keepdims=True);b=base[(np.arange(2)[None]!=s[:,None]).astype(int)];m=np.average(d['X'][ix],axis=0,weights=wt[ix]);sc=np.maximum(.045,np.sqrt(np.average((d['X'][ix]-m)**2,axis=0,weights=wt[ix])));m=m.astype('float32');sc=sc.astype('float32')
 cnt=d['cnt'];assert np.all(d['h']>0) and np.max(abs((d['h'][:,:,:,None]*d['H']).sum(2)-d['h0'][:,None,:]))<1e-7
 tt=[torch.tensor(y,dtype=torch.float32) for y in ((d['X']-m)/sc,d['h'],d['h']@FOLD,d['H'],cnt,b,d['f'],d['y'],wt)]
 dump(out/'start.json',dict(deps=srcs,versions={n:sha(P/n) for n in ('fit421.py','MODEL.md','PROTOCOL.md','actor421.py','source421.py')},oldfit=sha(V20/'fit1'/'exit.json'),counts=[len(k),len(ix),len(ids)],wire=wire));tk=time.monotonic();runs=[train(out,i,d,tt,ix,va,m,sc,base,wire) for i in range(2)];zz=merge(va,[dict(np.load(out/r['best']['file'])) for r in runs]);outcome=measured(va,zz['p'],zz['post']);err=np.max(abs((zz['p'][:,:,:,None]*zz['post']).sum(2)-zz['pre'][:,None,:]));assert err<1e-7
 dump(out/'exit.json',dict(complete=True,train=len(ix),train_funded=int(d['fund'][ix].sum()),validation=len(ids),roots=len(k),distinct_root_ids=int(len(np.unique(d['id']))),root_range=[int(d['id'].min()),int(d['id'].max())],validation_mix=outcome,validation_H=measured(va,va['h'],va['H']),validation_old=measured(va,va['h'],va['raw']),mean_weight=float(zz['g'].mean()),coherent=float(err),base=base.tolist(),runs=runs,fit_and_validation_seconds=time.monotonic()-tk,wall=time.monotonic()-time0));print('validation',outcome)
if __name__=='__main__':main(sys.argv[1]=='wire')
