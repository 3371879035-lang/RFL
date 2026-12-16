from engine442 import V,np,rd,wr,dig,hh,enc,time,PRE
from infer442 import forward
import torch,copy
from torch import nn
def readtrain():
 o=V/'practice';ss=rd(o/'done.json')['shards'];g=[]
 for s in ss:
  f=o/f"data_{s['i']}.npz";assert dig(f)==s['sha']
  with np.load(f) as z:g.append({k:z[k] for k in ('rt','X','ac','cost','inc','y','ch','legacy','analytic')})
 d={k:np.concatenate([y[k] for y in g]) for k in g[0]};N=len(d['rt']);ac=d['ac'];u=d['y'].mean(2);ar=np.arange(N)[:,None,None,None,None];br=np.arange(2)[None,:,None,None,None];base=u[np.arange(N)[:,None],np.arange(2)[None,:],d['inc'][:,None]][:,:,None,None,None];score=u[ar,br,ac];W=1-d['cost']/128.;aq=ac[:,:,:,1:5];ao=ac[:,:,:,0:1];sw=aq!=ao;wh=W[:,:,:,1:5];wo=W[:,:,:,0:1];gv=score[:,:,:,1:5];go=score[:,:,:,0:1];main=wh*(gv-go);cost=(wh-wo)*(go-base);tau=wh*(gv-base)-wo*(go-base)
 assert np.allclose(tau,main+cost) and np.all(main[~sw]==0)
 T=np.stack([sw.mean(-1),main.mean(-1),cost.mean(-1),tau.mean(-1)],axis=-1).astype('f4');return d,T
def run(d,T,name):
 torch.manual_seed(442031);torch.set_num_threads(4);rt=d['rt'];fold=np.array([hh('split442:'+str(r))%10 for r in rt]);keep=np.array([hh('dose442:'+str(r))%4==0 for r in rt]) if name=='quarter' else np.ones(len(rt),bool)
 sets=[np.flatnonzero(keep&m) for m in (fold<7,(fold==7)|(fold==8),fold==9)]
 E=[]
 for j,ii in enumerate(sets):
  rr=rt[ii];tg=T[ii].copy()
  if name=='shuffle':
   ix=np.argsort(rr,kind='stable');src=np.roll(ix,len(ix)//2);assert np.all(rr[ix]!=rr[src]);tg[ix]=T[ii[src]]
  _,key,count=np.unique(rr,return_inverse=True,return_counts=True);w=1/count[key];w=w/w.mean();X=d['X'][ii].reshape(-1,d['X'].shape[-1]);tt=tg.reshape(-1,4);ww=np.repeat(w,16).astype('f4');E.append([X,tt,ww,len(set(rr)),len(rr)])
 x,tr,weight,_,_=E[0];w0=weight.reshape(-1,4);mean=np.average(tr[:,3].reshape(-1,4),axis=0,weights=w0[:,0]).astype('f4')
 wm=lambda a:np.average(a,weights=weight)
 xm=np.average(x,axis=0,weights=weight).astype('f4');xs=np.sqrt(np.average((x-xm)**2,axis=0,weights=weight)).astype('f4');xs[xs<1.e-6]=1
 cond=np.divide(tr[:,1],tr[:,0],out=np.zeros(len(tr),'f4'),where=tr[:,0]>0);s1=max(.001,float(np.sqrt(wm(tr[:,0]*cond**2)/wm(tr[:,0]))));s2=max(.0002,float(np.sqrt(wm(tr[:,2]**2))));st=max(.001,float(np.sqrt(wm(tr[:,3]**2))))
 def cast(a):return torch.from_numpy(np.ascontiguousarray(a,dtype='f4'))
 Z=[(cast((x0-xm)/xs),cast(t0),cast(w0)) for x0,t0,w0,_,_ in E];X,Y,w=Z[0]
 net=nn.Sequential(nn.Linear(x.shape[-1],64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3));pbar=wm(tr[:,0])
 with torch.no_grad():
  net[-1].weight.zero_();net[-1].bias.copy_(cast(np.array([np.log(pbar/(1-pbar)),wm(tr[:,1])/(pbar*s1),wm(tr[:,2])/s2])))
 opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0003);lossfn=nn.BCEWithLogitsLoss(reduction='none');g=torch.Generator().manual_seed(44212);curve=[];best=None;state=None
 def metrics(data):
  xx,yy,ww=data
  with torch.no_grad():
   u=net(xx);pp=u[:,0].sigmoid();v=pp*u[:,1]*s1+u[:,2]*s2;return dict(mse=float((ww*(v-yy[:,3])**2).sum()/ww.sum()),switch_brier=float((ww*(pp-yy[:,0])**2).sum()/ww.sum()),yb=float((ww*yy[:,3]).sum()/ww.sum()),pred=float((ww*v).sum()/ww.sum()))
 for ep in range(65):
  if ep>0:
   for ix in torch.randperm(len(X),generator=g).split(768):
    u=net(X[ix]);y=Y[ix];v=u[:,0].sigmoid()*u[:,1]*s1+u[:,2]*s2
    yc=y[:,1]/torch.where(y[:,0]>0,y[:,0],1.);L=lossfn(u[:,0],y[:,0]) + y[:,0]*(u[:,1]-yc/s1)**2/pbar + (u[:,2]-y[:,2]/s2)**2 + ((v-y[:,3])/st)**2
    loss=(w[ix]*L).mean();opt.zero_grad();loss.backward();opt.step()
  if ep in (0,1,2,4,8,12,16,24,32,48,64):
   train=metrics(Z[0]);dev=metrics(Z[1]);curve.append(dict(epoch=ep,train=train,dev=dev))
   if best is None or dev['mse']<best['mse']:
    best=dict(epoch=ep,mse=dev['mse']);state=copy.deepcopy(net.state_dict())
 net.load_state_dict(state);par=dict(xm=xm,xs=xs,s1=s1,s2=s2,mean=mean)
 for j,(a,b) in enumerate(((0,1),(2,2),(4,3))):
  par['w'+str(b)]=net[a].weight.detach().numpy();par['b'+str(b)]=net[a].bias.detach().numpy()
 xc,yc,wc,_,_=E[2];raw,_=forward(xc,par);mc=np.tile(mean,len(yc)//4);A=np.stack([np.ones_like(mc),raw-mc],axis=-1);line=np.linalg.lstsq(A*np.sqrt(wc[:,None]),(yc[:,3]-mc)*np.sqrt(wc),rcond=None)[0];par['line']=line
 dst=V/'fit'/(name+'.npz');assert not dst.exists();np.savez(dst,**par)
 return dict(sha=dig(dst),best=best,epochs_run=64,learning_curve=curve,mean=mean,line=line,scale=[s1,s2,st],switch_fraction=pbar,part_cases=[z[4] for z in E],part_roots=[z[3] for z in E],feature_rows_fit=len(x),features=x.shape[-1],weights=int(sum(p.numel() for p in net.parameters())),calib_mse=float(np.average((mc+A@line-yc[:,3])**2,weights=wc)))
def main():
 o=V/'fit';o.mkdir();start=time.time();wr(o/'start.json',dict(utc=start,split='unseen-root',code=dig(V/'train442.py'),inference=dig(V/'infer442.py'),spec=dig(V/'FIT.md'),practice=dig(V/'practice'/'done.json')))
 d,T=readtrain();prior=set()
 for phase in ('practice','field'):
  for i in range(8):
   if phase=='practice':
    with np.load(PRE/phase/f'data_{i}.npz') as f:prior.update(f['root'].tolist())
   else:
    import gzip,json
    with gzip.open(PRE/phase/f'read_{i}.json.gz','rb') as fp:prior.update(r['root'] for r in json.load(fp))
 assert not set(d['rt'])&prior
 fits={}
 for k in ('learned','shuffle','quarter'):
  t=time.time();fits[k]=run(d,T,k);fits[k]['seconds']=time.time()-t;print(k,enc({z:fits[k][z] for z in ('best','line','mean','part_roots','seconds')}),flush=True)
 wr(o/'lock.json',dict(utc=time.time(),seconds=time.time()-start,phase='before new blind',models=fits,earlier_root_overlap=0,practice_roots=len(set(d['rt'])),code=dig(V/'train442.py'),runtime=dig(V/'infer442.py')))
if __name__=='__main__':main()

