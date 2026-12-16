from source418 import *
from actor418 import embedding,sym,DU,prediction,views,value_features,getv
import torch
from torch import nn
torch.set_num_threads(3)
def data(o):
 parts=[];en=dict(np.load(weights417(False)))
 for a in read(o/'audit.json')['workers']:
  path=o/f"data_{a['i']}.npz";assert sha(path)==a['sha']
  with np.load(path) as v:
   x=embedding(en,v['root'],v['px'],v['stats'],v['inc']);zs=sym(v['obs']);y=v['Y'];parts.append((x,zs,np.stack([(y==j).mean(1) for j in range(-2,3)],-1),y.mean(1),v['wave'],v['inc'],v['id']))
 return tuple(np.concatenate(col) for col in zip(*parts))
class Response(nn.Module):
 def __init__(self,x,o,f,seed):
  super().__init__();K=8;rg=np.random.default_rng(seed);N=len(x);fr=np.stack([(o==j).mean(1) for j in range(8)],-1);vec=np.concatenate((fr.reshape(N,-1)*.4,f.reshape(N,-1),(f@np.arange(-2,3))*1.2),1)
  ctr=[vec[rg.integers(N)]]
  for j in range(1,K):
   d=np.min(((vec[:,None,:]-np.stack(ctr))**2).sum(-1),axis=1);ctr.append(vec[rg.choice(N,p=d/d.sum())] if d.sum()>1e-15 else vec[j%N])
  ctr=np.stack(ctr)
  for _ in range(12):
   g=((vec[:,None]-ctr)**2).sum(-1).argmin(-1)
   for z in range(K):
    if (g==z).any():ctr[z]=vec[g==z].mean(0)
  mass=np.bincount(g,minlength=K)+.5;pp=[]
  for z in range(K):
   co=fr[g==z].sum(0)*4+.35;pp.append(np.log(co/co.sum(-1,keepdims=True)))
  self.register_buffer('xm',torch.tensor(x.mean(0),dtype=torch.float32));self.register_buffer('xs',torch.tensor(np.maximum(.14,x.std(0)),dtype=torch.float32))
  self.a=nn.Linear(x.shape[1],64);self.b=nn.Linear(64,48);self.p=nn.Linear(48,K);self.l=nn.Linear(48,K*16)
  with torch.no_grad():
   self.p.weight.mul_(.15);self.l.weight.mul_(.15);self.p.bias.copy_(torch.tensor(np.log(mass/mass.sum())));self.l.bias.copy_(torch.tensor(np.stack(pp).reshape(-1)))
 def forward(self,x):
  h=self.b(self.a((x-self.xm)/self.xs).tanh()).tanh();return self.p(h).softmax(-1),self.l(h).reshape(-1,8,2,8).softmax(-1)
 def save(self,path):
  d={'xm':self.xm.numpy(),'xs':self.xs.numpy()}
  for k in ('a','b','p','l'):d[k+'w']=getattr(self,k).weight.detach().numpy().T;d[k+'b']=getattr(self,k).bias.detach().numpy()
  with path.open('xb') as f:np.savez_compressed(f,**d)
def loss(net,tensors,ix,rg):
 x,o,fy,mu=tensors;xx=x[ix];z=o[ix];f=fy[ix];yy=mu[ix];pi,L=net(xx);n=len(ix);row=torch.arange(n);ts=np.argsort(rg.random((n,4)),axis=1);j=rg.integers(0,2,(2,n));target=z[row,ts[:,2],:];loss=xx.new_zeros(());q=pi
 for depth in range(3):
  m=(q[:,:,None,None]*L).sum(1);sig=torch.stack((m[:,:,0],m[:,:,1],m[:,:,2:6].sum(-1),m[:,:,6],m[:,:,7]),-1);pred=sig@sig.new_tensor([-2.,-1.,0.,1.,2.]);e=pred-yy
  loss=loss-(f*sig.clamp_min(1e-12).log()).sum(-1).mean()-.28*m.gather(-1,target[:,:,None]).clamp_min(1e-12).log().mean()+.7*((e[:,0]-e[:,1]).square().mean()+.5*e.square().mean())
  if depth<2:
   side=j[depth];obs=z[row,ts[:,depth],side];q=q*L[row,:,side,obs];q=q/q.sum(-1,keepdim=True)
 return loss/3
def fitfold(o,raw,train,val,wire,fold):
 x,obs,f,y,*_=raw;sd=418290+fold*1261;rg=np.random.default_rng(sd);torch.manual_seed(sd);net=Response(x[train],obs[train],f[train],sd);T=[torch.from_numpy(np.asarray(a,dtype=t)) for a,t in zip((x,obs,f,y),(np.float32,np.int64,np.float32,np.float32))];opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.004);cuts=[1,2] if wire else [3,9,18,30];curves=[];steps0=0
 for ep in range(1,cuts[-1]+1):
  ix=rg.permutation(train);tot=0
  for a in range(0,len(ix),160):
   ids=ix[a:a+160];obj=loss(net,T,ids,rg);opt.zero_grad();obj.backward();opt.param_groups[0]['lr']=.00018+.00095*(1+np.cos(np.pi*((ep-1)+a/len(ix))/cuts[-1]))/2;opt.step();tot+=obj.item()*len(ids);steps0+=1
  if ep in cuts:
   vr=np.random.default_rng(41851011);score=0.
   with torch.no_grad():
    for rep in range(4):
     for a in range(0,len(val),256):
      ids=val[a:a+256];score+=len(ids)*float(loss(net,T,ids,vr))
   score/=4*len(val);p=o/f'fold{fold}_epoch{ep}.npz';net.save(p);curves.append(dict(epoch=ep,loss=score,train=tot/len(ix),path=p.name,sha=sha(p)));print(fold,ep,score,flush=True)
 win=min(curves,key=lambda a:a['loss']);return dict(fold=fold,fit=len(train),valid=len(val),curves=curves,best=win,steps=steps0,parameters=sum(a.numel() for a in net.parameters()))
def calrows(pr,L,c,obs,y):
 n=len(pr);ii=np.arange(n);xy=[];Hlist=[([],None)]+[([(s,obs[:,k,s])],k) for k in range(4) for s in (0,1)]
 for H,used in Hlist:
  v=views(pr,L,c,H);feat=value_features(v,c,H);ret=np.zeros((n,2));U0=getv(y,v['old']);tapes=[t for t in range(4) if t!=used]
  for s in (0,1):
   for t in tapes:ret[:,s]+=getv(y,v['route'][ii,s,obs[:,t,s]])-U0
  ret/=len(tapes);xy.append((feat.reshape(-1,feat.shape[-1]),(ret-v['ev']).ravel(),np.full(n*2,1. if used is None else 1/8)))
 return [np.concatenate(v) for v in zip(*xy)]
def caldata(raw,ix,ws):
 x,obs,_,y,_,inc,_=raw;outs=[]
 for a in range(0,len(ix),384):
  jj=ix[a:a+384];pp,ls=zip(*[prediction(w,x[jj]) for w in ws]);outs.append(calrows(np.concatenate(pp,1)/len(ws),np.concatenate(ls,1),inc[jj],obs[jj],y[jj]))
 return [np.concatenate(v) for v in zip(*outs)]
def main(wire):
 st=time.monotonic();s=F/('wire_practice' if wire else 'practice1');o=F/('wire_fit' if wire else 'fit1');o.mkdir();raw=data(s);w=raw[4];allix=np.arange(len(w));val=allix if wire else np.flatnonzero(w%8==7);train=allix if wire else np.flatnonzero(w%8!=7);folds=[];foldws=[];cals=[];dump(o/'start.json',dict(input=sha(s/'audit.json'),protocol=sha(F/'LEARNING.md'),sha={k:sha(F/k) for k in ('actor418.py','train418.py')},inherited=sha(weights417(False)),wire=wire))
 for f in range(2):
  ix=train if wire else train[w[train]%2!=f];other=train if wire else train[w[train]%2==f];row=fitfold(o,raw,ix,val,wire,f);folds.append(row);fz=dict(np.load(o/row['best']['path']));foldws.append(fz);cals.append(caldata(raw,other,[fz]))
 X,z,wt=[np.concatenate(a) for a in zip(*cals)];V,v,wm=caldata(raw,val,foldws);m=np.average(X,weights=wt,axis=0);m[0]=0.;scale=np.maximum(.04,np.sqrt(np.average((X-m)**2,weights=wt,axis=0)));X=(X-m)/scale;V=(V-m)/scale;S=(X.T*wt)@X;vv=X.T@(wt*z);scores=[];ps=[]
 for a in (.0001,.001,.01,.1):
  rr=np.full(len(vv),a*wt.sum());rr[0]=0;b=np.linalg.solve(S+np.diag(rr),vv);scores.append(float(np.average((V@b-v)**2,weights=wm)));ps.append(b)
 ii=int(np.argmin(scores));np.savez_compressed(o/'critic.npz',b=ps[ii],m=m,s=scale);dump(o/'exit.json',dict(complete=True,folds=folds,critic_sha=sha(o/'critic.npz'),critic_dim=len(m),ridge=[.0001,.001,.01,.1][ii],scores=scores,raw_gain_mse=float(np.average(v**2,weights=wm)),actual_root_train=len(train),valid=len(val),wire=wire,wall=time.monotonic()-st));print('calibration',scores,flush=True)
if __name__=='__main__':main(sys.argv[1]=='wire')

