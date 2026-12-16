from source419 import *
from pair419 import context,describe,forward,forecasts,ridge,side
import torch
from torch import nn
torch.set_num_threads(3)
def dataset(o):
 M=oldactor(False);work=[];notes=[];err=0
 for sh in read(o/'audit.json')['workers']:
  f=o/f"data_{sh['i']}.npz";assert sha(f)==sh['sha']
  with np.load(f) as z:
   for a in range(0,len(z['root']),384):
    sl=slice(a,a+384);inc=z['inc'][sl];s=z['first'][sl];O=z['O'][sl];Y=z['Y'][sl].mean(1);n=len(inc);I=np.arange(n);x,pr,L=context(M,z['root'][sl],z['px'][sl],z['stats'][sl],inc);d=describe(M,x,pr,L,inc,s,z['receipt'][sl]);os=O[I,:,1-s];orr=O[I,:,s];ar=d['route'][I[:,None],0,orr];ass=d['route'][I[:,None],1,os];ab=ar*3+ass;freq=np.stack([(ab==j).mean(1) for j in range(9)],-1);u=np.stack((np.zeros(n),Y[I,s],Y[I,1-s]),axis=1);truth=(u[:,None,:]-u[:,:,None]).reshape(n,9);delta=(freq*truth).sum(1);base=u[I,d['stop']];yr=u[I[:,None],ar].mean(1)-base;ys=u[I[:,None],ass].mean(1)-base;assert np.max(abs(delta-(ys-yr)))<1e-8 and not np.any((d['p0']==0)&(freq>0));err=max(err,float(np.max(abs((d['p0']*d['g0']).sum(1)-d['raw']))))
    work.append(dict(X=d['X'],p0=d['p0'],g0=d['g0'],raw=d['raw'],oldgap=d['oldgap'],freq=freq,gap=truth,delta=delta,yr=yr,ys=ys,evr=d['evr'],evs=d['evs'],inc=inc,first=s,fund=z['fund'][sl],window=z['window'][sl],source=np.full(n,sh['i'])))
  notes.append(dict(source=sh['i'],sha=sh['sha']))
 assert err<2e-6
 return {k:np.concatenate([a[k] for a in work]) for k in work[0]},err,notes
def rmse(d,h,i):return float(np.mean((d['delta'][i]-h)**2))
def valid_summary(d,i,hat):
 ch=side(hat,d['oldgap'][i],d['first'][i]);orig=side(d['oldgap'][i],d['oldgap'][i],d['first'][i]);truth=d['delta'][i];return dict(n=len(i),switch=int(ch.sum()),old_switch=int(orig.sum()),gain_over_old=float(np.mean((ch-orig)*truth)),mse=rmse(d,hat,i),realized_pair_nonzero=int(np.sum(abs(truth)>1e-10)),mean_pred=float(hat.mean()),mean_true=float(truth.mean()))
def fit_ridge(o,d,tr,va,wt,m,sc):
 X=(d['X'][tr].astype(float)-m)/sc;V=(d['X'][va].astype(float)-m)/sc;S=(X.T*wt)@X
 # Common stop value cancels. Same design, weights and regularization => two absolute regressions give the same fitted difference.
 y=np.column_stack(((d['delta']-d['raw'])[tr],(d['yr']-d['evr'])[tr],(d['ys']-d['evs'])[tr]));bias=np.average(y,weights=wt,axis=0);B=X.T@(wt[:,None]*(y-bias));rr=[.001,.01,.1,1];ws=[];reports=[]
 for a in rr:
  bb=np.linalg.solve(S+np.eye(len(S))*(a*wt.sum()),B);pred=d['raw'][va]+bias[0]+V@bb[:,0];q=valid_summary(d,va,pred);same=float(max(np.max(abs(bb[:,0]-(bb[:,2]-bb[:,1]))),abs(bias[0]-(bias[2]-bias[1]))));assert same<1e-8;q.update(ridge=a,equality_max=same);reports.append(q);ws.append(bb[:,0])
 j=int(np.argmin([q['mse'] for q in reports]));np.savez_compressed(o/'ridge.npz',m=m,scale=sc,b=ws[j],bias=bias[0]);return dict(params=len(m)+1,grid=reports,selected=reports[j],sha=sha(o/'ridge.npz'))
class Net(nn.Module):
 def __init__(self,dim):
  super().__init__();self.a=nn.Linear(dim,64);self.h=nn.Linear(64,32);self.o=nn.Linear(32,18)
  with torch.no_grad():self.o.weight.mul_(.05);self.o.bias.zero_()
 def forward(self,x,p,g):
  y=self.o(self.h(self.a(x).tanh()).tanh());z=y[:,:9];v=p*torch.exp(z-z.max(1,keepdim=True).values);v=v/v.sum(1,keepdim=True);gf=(g+y[:,9:])*(1-torch.eye(3)).reshape(1,9);return v,gf,(v*gf).sum(1)
 def save(self,p,m,sc):
  w=dict(m=m.astype('float32'),scale=sc.astype('float32'))
  for k in ('a','h','o'):v=getattr(self,k);w[k+'w']=v.weight.detach().numpy().T;w[k+'b']=v.bias.detach().numpy()
  with p.open('xb') as f:np.savez_compressed(f,**w)
def select(d,ix,keys):return {k:d[k][ix] for k in keys}
def fit_nn(o,d,tr,va,wt,m,sc,ns,wire):
 torch.manual_seed(419271+2003*ns);rg=np.random.default_rng(4195193+1721*ns);net=Net(len(m));opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.006)
 tensors=[torch.tensor(v,dtype=torch.float32) for v in ((d['X']-m)/sc,d['p0'],d['g0'],d['freq'],d['gap'],d['delta'])];weights=np.zeros(len(d['X']));weights[tr]=wt;ww=torch.tensor(weights,dtype=torch.float32);scD=max(.00015,np.average(d['delta'][tr]**2,weights=wt));scG=max(.001,np.average((d['freq'][tr]*d['gap'][tr]**2).sum(1),weights=wt));cuts=[1,2] if wire else [3,9,18,36];report=[];steps=0;V=select(d,va,['X','p0','g0'])
 for ep in range(1,max(cuts)+1):
  perm=rg.permutation(tr);sm=0.
  for off in range(0,len(tr),112):
   ix=perm[off:off+112];x,p0,g0,f,g,delta=[t[ix] for t in tensors];p,gg,hat=net(x,p0,g0);l=(hat-delta)**2/scD+.40*(-f*p.clamp_min(1e-12).log()).sum(1)+.40*(f*(gg-g)**2).sum(1)/scG;obj=(l*ww[ix]).sum()/ww[ix].sum();opt.zero_grad();obj.backward();opt.param_groups[0]['lr']=.00013+.00105*(1+np.cos(np.pi*((ep-1)+off/len(tr))/max(cuts)))/2;opt.step();sm+=obj.item()*len(ix);steps+=1
  if ep in cuts:
   path=o/f'candidate_{ns}_epoch{ep}.npz';net.save(path,m,sc);wv=dict(np.load(path));pr,num=forward(V,wv);pred=num.sum(1);r=valid_summary(d,va,pred);r.update(epoch=ep,path=path.name,sha=sha(path),fit_loss=sm/len(perm),joint_nll=float(-np.mean((d['freq'][va]*np.log(np.maximum(pr,1e-12))).sum(1))));report.append(r);print(ns,ep,r['mse'],r['switch'],flush=True)
 best=min(report,key=lambda k:k['mse']);return dict(seed=ns,params=sum(p.numel() for p in net.parameters()),updates=steps,snapshots=report,best=best)
def go(wire):
 src=P19/('wire_practice' if wire else 'practice1');o=P19/('wire_fit' if wire else 'fit1');o.mkdir();st=time.monotonic();d,err,notes=dataset(src);N=len(d['X']);va=np.arange(N) if wire else np.flatnonzero((d['window']%5==4)&(d['fund']>0));tr=np.arange(N) if wire else np.flatnonzero(d['window']%5!=4);wt=np.where(d['fund'][tr]>0,1.,.25);m=np.average(d['X'][tr],weights=wt,axis=0);sc=np.maximum(.05,np.sqrt(np.average((d['X'][tr]-m)**2,weights=wt,axis=0)));dump(o/'start.json',dict(wire=wire,data=notes,protocol={n:sha(P19/n) for n in ('MODEL.md','PROTOCOL.md','fit419.py','pair419.py')},training_roots=len(tr),valid_roots=len(va)))
 rr=fit_ridge(o,d,tr,va,wt,m,sc);runs=[fit_nn(o,d,tr,va,wt,m,sc,i,wire) for i in range(2)];ww=[dict(np.load(o/r['best']['path'])) for r in runs];z=select(d,va,['X','p0','g0']);pred,pc,_=forecasts(z,ww);out=dict(complete=True,wall=time.monotonic()-st,tr=len(tr),tr_funded=int(d['fund'][tr].sum()),valid=len(va),valid_open=int((d['inc'][va]==0).sum()),valid_supported=int(d['inc'][va].sum()),roots=N,half_formula_max=err,ridge=rr,runs=runs,validation_ensemble=valid_summary(d,va,pred),validation_old=valid_summary(d,va,d['oldgap'][va]),validation_raw=valid_summary(d,va,d['raw'][va]),observed_valid_disagreement=float(np.mean(1-d['freq'][va][:,[0,4,8]].sum(1))),predicted_valid_disagreement=float(np.mean(1-pc[:,[0,4,8]].sum(1))))
 dump(o/'exit.json',out);print('held',out['validation_ensemble'],flush=True)
if __name__=='__main__':go(sys.argv[1]=='wire')

