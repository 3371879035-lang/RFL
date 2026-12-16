from common413 import *
from actor413 import category,features
def unpack_job(i):
 a=[];xx=[];yy=[];vv=[];ids=[];records=Counter()
 for root in (A.parent/'challenger_practice_v411'/'practice1',A/'practice1'):
  assert read(root/'exit.json')['complete']
  for dp in sorted((root/'capture'/str(i)).glob('*_practice')):
   tr=traces(dp)
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     h,g,q,s=r['h'],r['g'],r['q'],r['s'];o=r['first_test']['y'][str(q)];v=r['second_test']['y'][str(s)];opt=r['opts'];z=design(tr[k,h],g,opt);key,x=features(z,opt,g,q,s,o,v);ts=(r['third'],r['extra']);future=r['future'];assert len(future)==4 and all(len(t['y'])==6 for t in (*ts,*future))
     ys=np.zeros((6,6),np.int16);fval=[np.mean([t['y'][str(j)][1] for t in future]) for j in range(6)]+[0.]
     kk=s if v[1]+(q==s)*o[1]>0 else -1
     val=[]
     for j in range(6):
      for t in (*ts,*future):ys[j,category(t['y'][str(j)])]+=1
      val.append(sum(fval[samekeep(q,o[1],s,v[1],j,t['y'][str(j)][1])]-fval[kk] for t in ts)/2)
     a.append(key);xx.append(x);yy.append(ys);vv.append(val);ids.append(r['rt']);records[root.parent.name]+=1
 np.savez_compressed(P/'fit1'/f'practice_{i}.npz',key=np.concatenate(a).astype('int16'),X=np.concatenate(xx).astype('float32'),counts=np.concatenate(yy),V=np.asarray(vv,'float32').ravel(),ids=np.array(ids,'int64'));return i,dict(records)
def tables(key,c,v):
 # six trials for categorical law; one whole-action label averaged over two teaching trials per candidate
 def group(keys):
  ks,inv=np.unique(keys,axis=0,return_inverse=True);tot=np.zeros((len(ks),7));num=np.bincount(inv);np.add.at(tot,inv,np.column_stack((c,v)));return ks,inv,tot,num
 def normalize(sums,num,pseudo,mu):return (sums+pseudo*mu)/(num[:,None]+pseudo)
 data=np.column_stack((c,v));mean=data.mean(0);mean[:6]=(c.sum(0)+1)/(c.sum()+6)
 bk,ib,tb,nb=group(key[:,[0,2,3]]);BL=normalize(tb,nb,24,mean)
 kk,ik,tk,nk=group(key);bmap={tuple(v):i for i,v in enumerate(bk)};K=normalize(tk,nk,24,BL[[bmap[tuple(x)] for x in kk[:,[0,2,3]]]])
 return dict(key=kk,law=K,backkey=bk,backlaw=BL,prior=mean),K[ik]
def fit():
 import torch
 from torch import nn
 torch.set_num_threads(3);torch.manual_seed(413089)
 from actor413 import Actor
 ds=[]
 for i in range(8):
  with np.load(P/'fit1'/f'practice_{i}.npz') as d:ds.append([d[k] for k in ('key','X','counts','V')])
 key,x,c,v=(np.concatenate(k) for k in zip(*ds));y=c.astype('float32')/6;d,g=tables(key,y,v)
 m=x.mean(0,dtype='float64');s=np.maximum(x.std(0,dtype='float64'),.1);d.update(mean=m,std=s)
 X=torch.as_tensor(((x-m)/s).astype('float32'));Y=torch.from_numpy(y);V=torch.from_numpy(v);G=torch.tensor(g,dtype=torch.float32);L=G[:,:6].log()
 net=nn.Sequential(nn.Linear(X.shape[1],72),nn.Tanh(),nn.Linear(72,48),nn.Tanh(),nn.Linear(48,7));net[-1].weight.data.zero_();net[-1].bias.data.zero_()
 opt=torch.optim.AdamW(net.parameters(),lr=.0015);losses=[]
 for epoch in range(18):
  n=0;ls=0.
  for ids in torch.randperm(len(x)).split(1024):
   p=net(X[ids]);ent=-(Y[ids]*(L[ids]+p[:,:6]).log_softmax(1)).sum(1).mean();err=(p[:,6]-(V[ids]-G[ids,6])*100).square().mean();loss=ent+.005*err
   opt.zero_grad();loss.backward();opt.step();n+=len(ids);ls+=loss.item()*len(ids)
  losses.append(ls/n)
 for i,j in enumerate((0,2,4)):
  d['w'+str(i)]=net[j].weight.detach().numpy().T;d['b'+str(i)]=net[j].bias.detach().numpy()
 f=P/'fit1'/'actor.npz'
 with f.open('xb') as h:np.savez_compressed(h,**d)
 a=Actor(f);gg,cc=a.predict(key[:100],x[:100]);p=net(X[:100]).detach();tol=float(np.abs(cc[:,:6]-(L[:100]+p[:,:6]).softmax(1).numpy()).max());assert tol<1e-5
 return dict(program_examples=len(x),six_class_observations=np.sum(c,0).tolist(),loss_by_pass=losses,actor_numpy_vs_torch_max_abs=tol,parameters=sum(z.numel() for z in net.parameters()),freeze=sha(f))
if __name__=='__main__':
 out=P/'fit1';out.mkdir();t=time.monotonic();dump(out/'start.json',dict(inputs=[sha(x/'practice1'/'exit.json') for x in (A.parent/'challenger_practice_v411',A)],files={f:sha(P/f) for f in ('PROTOCOL.md','MODEL.md','actor413.py','common413.py','fit413.py')}))
 with ProcessPoolExecutor(8) as pool:rows=list(pool.map(unpack_job,range(8)))
 print('practice rows',rows,flush=True);res=fit();dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-t,cases=rows,**res));print(res,flush=True)

