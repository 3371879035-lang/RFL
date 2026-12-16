from source424 import *
from actor424 import idx,propensity,after,DU8
import torch
from torch import nn
torch.set_num_threads(3)
def T(a):return torch.as_tensor(a,dtype=torch.float32)
def load_data():
 bu=[];src=read(P24/'data1'/'done.json')
 for r in src['workers']:
  f=P24/'data1'/f"{r['tag']}_{r['i']}.npz";assert sha(f)==r['sha'];a=dict(np.load(f));bu.append(a)
 return {k:np.concatenate([b[k] for b in bu]) for k in bu[0]}
def prep(d,ix):
 x=d['x'];wt=np.where(d['fund'][ix]>0,1.,.25);m=np.average(x[ix],axis=0,weights=wt).astype('f');s=np.maximum(.07,np.sqrt(np.average((x[ix]-m)**2,axis=0,weights=wt))).astype('f');return T((x-m)/s),m,s
def nnhead(k,out,zero=True):
 net=nn.Sequential(nn.Linear(k,32),nn.Tanh(),nn.Linear(32,out))
 if zero:nn.init.zeros_(net[2].weight);nn.init.zeros_(net[2].bias)
 return net
def save_net(o,f,net,m,s):
 path=o/f;np.savez_compressed(path,mx=m,sx=s,W0=net[0].weight.detach().numpy().T,b0=net[0].bias.detach().numpy(),W1=net[2].weight.detach().numpy().T,b1=net[2].bias.detach().numpy());return {'file':f,'sha':sha(path),'nparam':sum(p.numel() for p in net.parameters())}
def ps(net,X,P,b):
 y=net(X[b])+torch.where(P[b]>0,P[b].clamp_min(1e-30).log(),-1e20).reshape(-1,32);return y.reshape(-1,2,16).softmax(-1).reshape(-1,2,2,8)
def pfit(d,ix,allidx,o,k):
 torch.manual_seed(424779+k);rng=np.random.default_rng(424557+k);X,m,s=prep(d,ix);P=T(d['mass0']);F=T(d['F']);W=T(np.where(d['fund'],1.,.25));net=nnhead(X.shape[1],32);opt=torch.optim.AdamW(net.parameters(),lr=.002);bs=384
 for ep in range(12):
  order=rng.permutation(ix)
  for j in range(0,len(order),bs):
   b=order[j:j+bs];pred=ps(net,X,P,b);loss=(-(F[b]*pred.clamp_min(1e-26).log()).sum((2,3)).mean(-1)*W[b]).sum()/W[b].sum();opt.zero_grad();loss.backward();opt.step()
 with torch.no_grad():O=torch.cat([ps(net,X,P,i) for i in np.array_split(allidx,32)]).numpy()
 return O,save_net(o,f'p{k}.npz',net,m,s)
def predict(net,X,SS,b,mode):
 p,H,sg,m=SS;ix=idx(mode);dim=int(ix.max()+1);n=len(b);f=net(X[b]).reshape(n,2,2*dim+4);r=f[:,:,:dim*2].reshape(n,2,dim,2)[:,:,ix,:].reshape(n,2,2,8,2);g=r+sg[b][:,:,None]+f[:,:,-4:-2][:,:,None,None,:]*H[b]+f[:,:,-2:][:,:,None,None,:]*T(DU8)[None,None,None,:,None]
 return m[b][:,None,None,None,:]+g-(p[b][...,None]*g).sum((2,3),keepdim=True)
def gfit(d,o,tr,va,p,mode):
 torch.manual_seed(424663);rng=np.random.default_rng(424789);ix=idx(mode);dim=int(ix.max()+1);X,m,s=prep(d,tr);H=d['hist']
 if mode!='full':
  n=len(p);M=np.eye(dim,dtype='f')[ix];R=p.reshape(n,2,16);den=R@M;K=np.einsum('nqra,nqr,rd->nqda',H.reshape(n,2,16,2),R,M,optimize=True)/np.maximum(1e-30,den[...,None]);H=K[:,:,ix,:].reshape(n,2,2,8,2)
 SS=list(map(T,[p,H,d['sg'],d['m']]));Y=T(d['Y']);F=T(d['F']);W=T(np.where(d['fund'],1.,.25));base=d['base'];Q=d['q'];net=nnhead(X.shape[1],2*(dim*2+4));opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.0003);history=[];win=1e6;bs=384
 def metric(b):
  v=predict(net,X,SS,b,mode);err=v-Y[b][:,None,None,None,:];loss=[]
  for q in (0,1):
   a=err[:,q,:,:,q];c=err[:,q,:,:,1-q];valid=T(base[b]==1-q)[:,None,None];loss.append(((a.square()+valid*(c.square()+(a-c).square()))/(1+2*valid)*F[b, q]).sum((1,2)))
  return torch.stack(loss,1),v
 for ep in range(1,31):
  order=rng.permutation(tr)
  for j in range(0,len(order),bs):
   b=order[j:j+bs];v,_=metric(b);loss=(v.mean(1)*W[b]).sum()/W[b].sum();opt.zero_grad();loss.backward();opt.param_groups[0]['lr']=.00005+.00070*(1+np.cos(np.pi*((ep-1)+j/len(order))/30))/2;opt.step()
  if ep in (3,9,18,30):
   with torch.no_grad():
    zz=[metric(b)[0].numpy()[np.arange(len(b)),Q[b]] for b in np.array_split(va,12)];v=float(np.concatenate(zz).mean());history.append({'epoch':ep,'margin_mse':v})
    if v<win:
     win=v;selected=dict(**history[-1],**save_net(o,f'{mode}_{ep}.npz',net,m,s));k=va[0];w=dict(np.load(o/selected['file']));v0=after(d['x'][k],p[k],d['hist'][k],d['sg'][k],d['m'][k],w,mode);err=float(np.max(np.abs(v0-metric([k])[1][0].numpy())));assert err<2e-5;selected['numpy_maxerr']=err
 print(mode,selected,flush=True);return dict(selected=selected,history=history)
if __name__=='__main__':
 d=load_data();o=P24/'fit1';o.mkdir();t=time.monotonic();ids=d['id'];I=np.arange(len(ids));tr=I[d['w']%5!=4];va=I[(d['w']%5==4)&(d['fund']>0)];assert not set(ids[tr])&set(ids[va]);rg=np.random.default_rng(424173);uid,rev=np.unique(ids,return_inverse=True);fold=rg.integers(0,2,len(uid))[rev];dump(o/'start.json',dict(data=sha(P24/'data1'/'done.json'),train=len(tr)//3,validation=len(va)//3,protocol=sha(P24/'PROTOCOL.md'),source={n:sha(P24/n) for n in ('MODEL.md','train424.py','actor424.py','source424.py')}))
 filled=np.empty_like(d['mass0']);ens=np.zeros_like(filled);pw=[]
 for k in (0,1):
  a=tr[fold[tr]!=k];b=tr[fold[tr]==k];assert not set(ids[a])&set(ids[b]);pp,w=pfit(d,a,I,o,k);filled[b]=pp[b];ens+=pp/2;pw.append(w)
 sel=d['w']%5==4;filled[sel]=ens[sel];pf=[dict(np.load(o[w['file']])) for w in pw];k=va[0];assert np.max(np.abs(propensity(d['x'][k],d['mass0'][k],pf)-filled[k]))<1e-6;ll=lambda p:float(-(d['F'][va]*np.log(np.maximum(p[va],1e-26))).sum((2,3)).mean());pd={'held_receipt_logloss':ll(ens),'historical_logloss':ll(d['mass0'])}
 heads={n:gfit(d,o,tr,va,filled,n) for n in ('full','typed','sign')};dump(o/'exit.json',dict(complete=True,p=pw,heads=heads,probability=pd,wall=time.monotonic()-t,training_unique=len(set(ids[tr])),validation_unique=len(set(ids[va])),start=sha(o/'start.json')));print(pd,flush=True)
