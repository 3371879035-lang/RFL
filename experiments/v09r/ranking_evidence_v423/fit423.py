from source423 import *
from actor423 import engine
import torch
torch.set_num_threads(3)
from torch import nn
def tensor(x):return torch.as_tensor(x,dtype=torch.float32)
def evaluate(net,S,b,mode,details=False):
 x,A,p,U,L,F,Y,H,base=S
 x,A,p,U,L,F,Y,H,base=[z[b] for z in S];n=len(x);I=torch.arange(n);G=net(x);pi=(p.log()+G[:,:6]).softmax(-1);ty,tb,s0,s1=torch.nn.functional.softplus(G[:,6:10]+.5413249).T;u=A+G[:,10:12];val=u[:,None,:]+(U-(pi[:,:,None]*U).sum(1,keepdim=True))*torch.stack((s0,s1),-1)[:,None,:];l=L.reshape(n,2,2,5,6);y=l.sum(2);r=(y*p[:,None,None,:]).sum(-1);v=r[:,:,:,None]*torch.exp(ty[:,None,None,None]*(y.clamp_min(1e-30).log()-r[:,:,:,None].clamp_min(1e-30).log()));v=v/v.sum(2,keepdim=True);lb=l/y[:,:,None].clamp_min(1e-30);rb=(l*p[:,None,None,None,:]).sum(-1)/r[:,:,None];bb=rb[:,:,:,:,None]*torch.exp(tb[:,None,None,None,None]*(lb.clamp_min(1e-30).log()-rb[:,:,:,:,None].clamp_min(1e-30).log()));bb=bb/bb.sum(2,keepdim=True).clamp_min(1e-30);joint=bb*v[:,:,None]*pi[:,None,None,None,:];mass=joint.sum(-1);V=joint.sum(2);sg=V/V.sum(-1,keepdim=True);post=torch.where(mass[...,None]>0,joint/mass[...,None].clamp_min(1e-30),sg[:,:,None]);freq=F.reshape(n,2,2,5)
 if mode=='sign':post=sg[:,:,None].expand_as(post)
 mu=(post[...,None]*val[:,None,None,None,:,:]).sum(-2);err=mu-Y[:,None,None,None,:];marg=[]
 for q in (0,1):
  other=1-q;ok=(base==other).float()[:,None,None];marg.append((err[:,q,:,:,q].square()+ok*(err[:,q,:,:,other].square()+(err[:,q,:,:,q]-err[:,q,:,:,other]).square()))/(1+2*ok))
 mse=(torch.stack(marg,1)*freq).sum((2,3)).mean(1);ce=(-(post.clamp_min(1e-18).log()*H[:,None,None,None,:]).sum(-1)*freq).sum((2,3)).mean(1)
 if mode=='sign':nll=-(V.sum(-1).clamp_min(1e-18).log()*freq.sum(2)).sum(-1).mean(1)
 else:nll=-(mass.clamp_min(1e-18).log()*freq).sum((2,3)).mean(1)
 if details:return pi,u,mass,post,mu
 return mse,ce,nll
def fit(d,tr,va,mode,o,wire):
 torch.manual_seed(423772);rng=np.random.default_rng(423884);w=np.where(d['fund'][tr]>0,1.,.25);m=np.average(d['x'][tr],axis=0,weights=w).astype('f');sc=np.maximum(.07,np.sqrt(np.average((d['x'][tr]-m)**2,axis=0,weights=w))).astype('f');X=(d['x']-m)/sc;h=40;net=nn.Sequential(nn.Linear(X.shape[1],h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,12));nn.init.zeros_(net[4].weight);nn.init.zeros_(net[4].bias);nm='incident' if mode=='incident' else 'rank';S=list(map(tensor,[X,d['A'],d['pi'],d['U'],d[nm],d['Fo' if mode=='incident' else 'F'],d['Y'],d['H'],d['base']]));opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0002);wt=tensor(np.where(d['fund']>0,1.,.25));cut=[1,2] if wire else [4,12,24,36];history=[];best=float('inf');steps=0
 for ep in range(1,max(cut)+1):
  ix=rng.permutation(tr);net.train()
  for off in range(0,len(ix),384):
   b=ix[off:off+384];a,c,l=evaluate(net,S,b,mode);loss=((a+.08*c+.025*l)*wt[b]).sum()/wt[b].sum()
   opt.zero_grad();loss.backward();opt.param_groups[0]['lr']=.00015+.00125*(1+np.cos(np.pi*((ep-1)+off/len(ix))/max(cut)))/2;opt.step();steps+=1
  if ep in cut:
   net.eval()
   with torch.no_grad():
    zz=[evaluate(net,S,va[i:i+512],mode) for i in range(0,len(va),512)];ms,ce,nll=[float(torch.cat(x).mean()) for x in zip(*zz)];v=ms+.08*ce;row=dict(epoch=ep,mse=ms,rank_logloss=ce,receipt_logloss=nll,selection=v);history.append(row)
    if v<best:
     best=v;fine={'m':m,'sc':sc}
     for j,k in enumerate([0,2,4]):fine['W'+str(j)]=net[k].weight.detach().numpy().T.copy();fine['b'+str(j)]=net[k].bias.detach().numpy().copy()
     b=int(va[0]);z={k:d[k][b] for k in ('x','A','pi','U',nm)};f=engine(z,fine,mode);a,u,mass,post,mu=evaluate(net,S,[b],mode,True);st=[(f[k],t[0].numpy()) for k,t in zip(('pi','u','mass','post','mu'),(a,u,mass,post,mu))];err=max(np.max(abs(l-r)) for l,r in st);assert err<3e-5,err;fn=o/(mode+f'_{ep}.npz');np.savez_compressed(fn,**fine);selected=dict(**row,sha=sha(fn),file=fn.name,wire_error=float(err))
 print(mode,selected,flush=True);return dict(best=selected,points=history,steps=steps,parameters=sum(p.numel() for p in net.parameters()))
if __name__=='__main__':
 wire=sys.argv[1]=='wire';o=P23/('wire_fit' if wire else 'fit1');o.mkdir();tick=time.monotonic();blocks=[];sources={};ids=[]
 for tag in (['wire'] if wire else ['old','new']):
  s=P23/('sample_'+tag);meta=read(s/'done.json');sources[tag]=sha(s/'done.json')
  for b in meta['workers']:
   f=s/f"s_{b['i']}.npz";assert sha(f)==b['sha'];blocks.append(dict(np.load(f)));ids.append(np.full(len(blocks[-1]['w']),b['i']))
 d={k:np.concatenate([a[k] for a in blocks]) for k in blocks[0]};ix=np.arange(len(d['w']));tr=ix if wire else ix[d['w']%5!=4];va=ix if wire else ix[(d['w']%5==4)&(d['fund']>0)];overlap=set(d['id'][tr])&set(d['id'][va]);assert wire or not overlap
 dump(o/'start.json',dict(sources=sources,versions={k:sha(P23/k) for k in ('actor423.py','fit423.py','MODEL.md')},wire=wire,train_cases=len(tr)//3,val_cases=len(va)//3));mm={k:fit(d,tr,va,k,o,wire) for k in ('rank','sign','incident')};dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-tick,models=mm,train_cases=len(tr)//3,val_cases=len(va)//3,train_rare_branches=int((d['hp'][tr]<=.05).sum()),val_rare_branches=int((d['hp'][va]<=.05).sum()),unique_train_ids=len(set(d['id'][tr])),unique_val_ids=len(set(d['id'][va])),actual_overlap=len(overlap),start=sha(o/'start.json')))
