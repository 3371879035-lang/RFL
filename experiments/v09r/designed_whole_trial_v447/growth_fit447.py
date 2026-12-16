from world447 import ROOT,rd,wr,dig,enc,hh,np,Counter,time,sys
from policy447 import Forecast,codes,K,NZ,YV,ten,torch
from torch.nn import functional as F
def join(phases):
 parts=[]
 for ph in phases:
  o=ROOT/ph;m=rd(o/'done.json')
  for row in m['shards']:
   p=o/f"data_{row['i']}.npz";assert dig(p)==row['npz']
   with np.load(p) as f:parts.append({k:f[k] for k in ('rt','X','d','pi','a','n','sa','sn','ca','cn','Y','F','V')})
 return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
def codebook(X,P,tr):
 mx=X[tr].mean(0);sx=(X[tr].var(0)+.02**2)**.5;mp=P[tr].mean(0);sp=(P[tr].var(0)+.10**2)**.5;u=(P[tr]-mp)/sp;rng=np.random.default_rng(447563);c=[u[np.argmin((u**2).sum(1))]];dd=((u-c[0])**2).sum(1)
 for t in range(1,K):
  v=u[rng.choice(len(u),p=dd/dd.sum())];c.append(v);dd=np.minimum(dd,((u-v)**2).sum(1))
 c=np.stack(c)
 for _ in range(24):
  j=codes(u,0.,1.,c);cc=np.stack([u[j==k].mean(0) if np.any(j==k) else c[k] for k in range(K)])
  if np.max(abs(cc-c))<1.e-5:break
  c=cc
 return dict(mx=mx,sx=sx,mp=mp,sp=sp,C=c)
def adjusted(l,p,t):
 mixed=torch.logsumexp(l+p.clamp_min(1e-15).log()[:,:,None],dim=1,keepdim=True);return (t*l+(1-t)*mixed).log_softmax(-1)
def one(net,T,ix,t=1.,freq=None):
 x,d,z,s,tar,price,w=[v[ix] for v in T];h=net.h(x);p0=net.pr(h).log_softmax(-1);a,pa=net.obs(h,d,torch.full_like(d,NZ));b,pb=net.obs(h,d,z);i=torch.arange(len(x));y=ten(YV);a=adjusted(a,p0.exp(),t) if t!=1. else a;l1=a[i,:,z];p1=(p0+l1).log_softmax(-1);b=adjusted(b,p1.exp(),t) if t!=1. else b;l2=b[i,:,s];p2=(p1+l2).log_softmax(-1);ce=[-(tar*v).sum(-1) for v in (p0,p1,p2)];mu=tar@y;mse=[(v.exp()@y-mu)**2 for v in (p0,p1,p2)]
 cond=-(tar*freq*(l1+l2)).sum(-1) if freq is not None else -(tar*(l1+l2)).sum(-1);cost=((pa-price[:,0])**2+(pb-price[:,1])**2)
 loss=ce[0]+ce[1]+1.5*ce[2]+2.*(mse[0]+mse[1]+mse[2])+.45*cond+6*cost;ss=torch.stack((ce[0],ce[1],ce[2],mse[0],mse[1],mse[2],cost,cond),1);return w@loss/w.sum(),(w[:,None]*ss).sum(0),w.sum()
def valid(model,T,ix,t):
 a=np.zeros(8);w=0.
 with torch.no_grad():
  for j in range(0,len(ix),384):
   _,vals,ww=one(model,T,ix[j:j+384],t);a+=vals.numpy();w+=float(ww)
 return (a/w).tolist()
def fixed_design(net,T,idx,t,D,w):
 mu=[]
 with torch.no_grad():
  for q in range(0,len(idx),320):
   ids=idx[q:q+320];x,d,z,s=[v[ids] for v in T[:4]];h=net.h(x);p=net.pr(h).softmax(-1);i=torch.arange(len(ids));a,_=net.obs(h,d,torch.full_like(d,NZ));aa=adjusted(a,p,t);p=(p.log()+aa[i,:,z]).softmax(-1);b,_=net.obs(h,d,z);bb=adjusted(b,p,t);p=(p.log()+bb[i,:,s]).softmax(-1);mu.extend((p@ten(YV)).tolist())
 mu=np.array(mu);old=D['F'][idx]==D['V'][idx];after=np.where(mu==0,old,mu>0);gain=(after.astype(int)-old.astype(int))*D['Y'][idx].mean(1)*(1-(D['ca'][idx]+D['cn'][idx])/128.);ds=D['d'][idx];val=[float(np.average(gain[ds==d],weights=w[idx][ds==d])) for d in range(5)];return int(np.argmax(val)),val
def main(stage):
 assert stage in ('more','replay');name='extended_model' if stage=='more' else 'replay_model';ph=['practice','trial']+(['long_practice'] if stage=='more' else []);o=ROOT/name;o.mkdir();tt=time.time();wr(o/'start.json',dict(utc=tt,phase=ph,locks={v:dig(ROOT/v/'done.json') for v in ph},source={v:dig(ROOT/v) for v in ('policy447.py','growth_fit447.py','LONGER.md','learned_model/lock.json')}));D=join(ph);rt=D['rt'];u,iv,n=np.unique(rt,return_inverse=True,return_counts=True);fit=np.array([hh('fit447:'+str(k))%5!=0 for k in rt]);ii=np.arange(len(rt));nds=D['d'];px=D['pi'][ii,nds];w=1/n[iv]/(5*px);Y=np.stack([(D['Y']==k).mean(1) for k in range(-2,3)],1);z0=D['a'];z1=D['n']
 if stage=='boot':
  # fit-only pool for both trials. Duplicate X to align public row & the two streams; resulting X moments unchanged.
  proc=codebook(np.tile(D['X'],(2,1)),np.concatenate([z0,z1]),np.tile(fit,2))
 else:
  lp=rd(ROOT/'learned_model'/'lock.json');assert dig(ROOT/'learned_model'/'processing.npz')==lp['processing']
  with np.load(ROOT/'learned_model'/'processing.npz') as f:proc=dict(f)
 np.savez_compressed(o/'processing.npz',**proc)
 z=5*codes(z0,proc['mp'],proc['sp'],proc['C'])+D['sa']+2;s=5*codes(z1,proc['mp'],proc['sp'],proc['C'])+D['sn']+2;X=ten((D['X']-proc['mx'])/proc['sx']);price=np.stack([D['ca'],D['cn']],1)/128.;T=(X,ten(nds,torch.long),ten(z,torch.long),ten(s,torch.long),ten(Y),ten(price),ten(w/w.mean()))
 rng=np.random.default_rng(4471121);torch.manual_seed(4471121);net=Forecast(X.shape[1]);prior=(w[fit]@Y[fit]+.2)/(w[fit].sum()+1.);freq=(np.maximum(prior,.002))**(-.5);freq=ten(freq/(freq@prior));best=None;hist=[]
 if stage=='boot':
  with torch.no_grad():net.pr.bias.copy_(ten(np.log(prior)));net.price.bias.fill_(-.7)
 else:net.load_state_dict(torch.load(ROOT/'learned_model'/'model.pt',map_location='cpu',weights_only=True))
 lr=.0012 if stage=='boot' else .00055;opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.003)
 oldn=sum(sum(r['n'] for r in rd(ROOT/ph0/'done.json')['shards']) for ph0 in ('practice','trial'))
 common_ix=ii[(ii<oldn)&~fit]
 nnew=0
 for shard in rd(ROOT/'long_practice'/'done.json')['shards']:
  with np.load(ROOT/'long_practice'/('data_%d.npz'%shard['i'])) as zz:nnew+=sum(hh('fit447:'+str(k))%5!=0 for k in zz['rt'])
 target=int(fit[:oldn].sum())+nnew
 for ep in range(1,(40 if stage=='boot' else 28)+1):
  net.train();order=rng.permutation(ii[fit]);order=np.r_[order,rng.choice(ii[fit],target-len(order),replace=True)];rng.shuffle(order);assert len(order)==target
  for n0 in range(0,len(order),160):
   loss,_,_=one(net,T,order[n0:n0+160],1.,freq);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
  if ep in (2,4,8,12,16,20,24,28,32,40):
   net.eval();v=valid(net,T,common_ix,1.);score=v[2]+2*v[5]+.3*v[1]+.1*v[7];hist.append([ep,score,v])
   if best is None or score<best[0]:best=(score,ep,{k:z.detach().clone() for k,z in net.state_dict().items()})
 net.load_state_dict(best[2]);net.eval();cal=[]
 for t in (0.,.25,.5,.75,1.,1.25):
  vv=valid(net,T,common_ix,t);cal.append([t,vv[2]+2*vv[5]+.3*vv[1],vv])
 temp=min(cal,key=lambda z:z[1])[0];fix,table=fixed_design(net,T,common_ix,temp,D,w);torch.save(net.state_dict(),o/'model.pt');m=dict(utc=time.time(),seconds=time.time()-tt,temperature=temp,global_design=fix,global_practice_utility=table,trace=hist,calibration=cal,best_epoch=best[1],phase=ph,training_rows_per_epoch=target,updates_per_epoch=(target+159)//160,scheduled_epochs=28,common_validation_roots=len(set(rt[common_ix])),common_validation_rows=len(common_ix),n=len(rt),fit_roots=len(set(rt[fit])),validation_roots=len(set(rt[~fit])),samples_by_design=np.bincount(nds,minlength=5),raw_natural_return_hist=(Y*24).sum(0).astype(int),nparam=sum(v.numel() for v in net.parameters()),sha=dig(o/'model.pt'),processing=dig(o/'processing.npz'));wr(o/'lock.json',m);print(enc({k:m[k] for k in ('seconds','temperature','best_epoch','n','fit_roots','validation_roots','samples_by_design','raw_natural_return_hist','nparam')}),flush=True)
if __name__=='__main__':main(sys.argv[1])
