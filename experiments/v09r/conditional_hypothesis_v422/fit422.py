from source422 import P22,read,sha,dump,np,sys,time
import torch
torch.set_num_threads(2)
def t(a):return torch.as_tensor(a,dtype=torch.float32)
def scores(theta,data,mask):
 x,A,p,U,mv,m,F,Y=data;v=x@theta;w=v[:,:3].softmax(-1);g=v[:,3].sigmoid() if not mask else torch.zeros_like(v[:,3]);g=g[:,None,None,None];p0=p.sum(-1,keepdim=True)*p.sum(2,keepdim=True);pg=g*p+(1-g)*p0;post=g*p/pg.clamp_min(1e-18);mu=w[:,0,None,None,None,None]*A[:,None,None,None,:]+w[:,1,None,None,None,None]*m[:,None,None,None,:]+w[:,2,None,None,None,None]*((1-post[:,:,:,:,None])*mv[:,:,None,:,:]+post[:,:,:,:,None]*U)
 loss=((mu-Y[:,None,None,None,:]).square()*F[:,:,:,:,None]).sum((2,3)).mean((1,2));conditional=pg/pg.sum(-1,keepdim=True).clamp_min(1e-18);nll=-(F*conditional.clamp_min(1e-12).log()).sum((2,3)).mean(1);return loss,nll
def model(o,nm,d,tr,va,mean,sc,wt,wire):
 mode='placebo' if nm=='placebo' else 'mine';ds=[t(k) for k in ((d['X']-mean)/sc,d['A'],d[mode+'_p'],d[mode+'_mu'],d[mode+'_mv'],d[mode+'_m'],d[mode+'_f'],d['Y'])];ww=t(wt);theta=torch.nn.Parameter(torch.zeros((ds[0].shape[1],4)));opt=torch.optim.Adam([theta],lr=.027);rng=np.random.default_rng(4226711);steps=0;points=[];bestval=np.inf;cuts=[1,2] if wire else [3,9,18,36]
 def result(ix):
  with torch.no_grad():
   a,b=scores(theta,[p[ix] for p in ds],nm=='null');return dict(future_mse=float(a.mean()),conditional_logloss=float(b.mean()),objective=float((a+.10*b).mean()))
 for ep in range(1,max(cuts)+1):
  idx=rng.permutation(tr)
  for off in range(0,len(idx),192):
   b=idx[off:off+192];a,c=scores(theta,[p[b] for p in ds],nm=='null');loss=((a+.10*c)*ww[b]).sum()/ww[b].sum()
   opt.zero_grad();loss.backward();opt.param_groups[0]['lr']=.002+.023*(1+np.cos(np.pi*((ep-1)+off/len(idx))/max(cuts)))/2;opt.step();steps+=1
  if ep in cuts:
   rep=result(va);rep['epoch']=ep;points.append(rep)
   if rep['objective']<bestval:
    bestval=rep['objective'];best=dict(rep);fn=o/f'{nm}_{ep}.npz';np.savez_compressed(fn,m=mean,scale=sc,theta=theta.detach().numpy().copy());best.update(file=fn.name,sha=sha(fn))
 print(nm,best,steps,flush=True);return dict(best=best,updates=steps,checkpoints=points,free_parameters=12 if nm=='null' else 16)
def main(wire):
 src=P22/('wire_cal' if wire else 'cal1');o=P22/('wire_fit' if wire else 'fit1');o.mkdir();tick=time.monotonic();blocks=[]
 for row in read(src/'done.json')['workers']:
  f=src/f"cal_{row['i']}.npz";assert sha(f)==row['sha'];blocks.append(dict(np.load(f)))
 d={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]};ix=np.arange(len(d['w']));tr=ix if wire else ix[d['w']%5!=4];va=ix if wire else ix[(d['w']%5==4)&(d['fund']>0)];wt=np.where(d['fund']>0,1.,.25);mean=np.average(d['X'][tr],axis=0,weights=wt[tr]);sc=np.maximum(.03,np.sqrt(np.average((d['X'][tr]-mean)**2,axis=0,weights=wt[tr])));mean[0]=0;sc[0]=1;mean,sc=mean.astype('float32'),sc.astype('float32');assert len(tr)%3==len(va)%3==0
 dump(o/'start.json',dict(cal=sha(src/'done.json'),versions={n:sha(P22/n) for n in ('MODEL.md','PROTOCOL.md','fit422.py','actor422.py','parent422.py','public422.py')},train_cases=len(tr)//3,validation_cases=len(va)//3));t1=time.monotonic();ms={nm:model(o,nm,d,tr,va,mean,sc,wt,wire) for nm in ['mine','null','placebo']};rare=(np.maximum(d['hp'],d['lp'])<=.05)
 dump(o/'exit.json',dict(complete=True,models=ms,fit_seconds=time.monotonic()-t1,wall=time.monotonic()-tick,n_cases=len(ix)//3,train_cases=len(tr)//3,validation_cases=len(va)//3,train_anchor_branches=len(tr),validation_anchor_branches=len(va),rare_training_branches=int(rare[tr].sum()),rare_validation_branches=int(rare[va].sum()),start=sha(o/'start.json')));print('done',len(tr),len(va),flush=True)
if __name__=='__main__':main(sys.argv[1]=='wire')
