from program402 import *
from pathlib import Path
import torch
from torch import nn
import copy
P=Path(__file__).resolve().parent;A401=P.parent/'practice_to_revise_v401'
def weights(m):return [v.detach().numpy().copy() for k in m if isinstance(k,nn.Linear) for v in (k.weight,k.bias)]
class Learning:
 def __init__(self,i,k,cfg):
  seed=cfg['seed']+i*313+int(k=='T');self.i=i;self.k=k;self.r=np.random.default_rng(seed);torch.manual_seed(seed);torch.set_num_threads(1)
  self.E=Ridge(Z0,4,4.);self.S=Ridge(Z0+8,6,9.);self.O=Ridge(Z0+8,6,9.);self.treeF=[];self.treeV=[];self.treeW=[];d=dict(np.load(A401/'archive'/f'{i}_{k}.npz'));X=d['X'];I=d['keys'];Y=d['end'];by={}
  for rt in np.unique(I[:,1]):
   ids=np.flatnonzero(I[:,1]==rt);ee=np.unique(I[ids,3]);n=len(ids);rec=I[ids[0]];vals=np.full(4,np.nan)
   for e in ee:
    row=I[ids[I[ids,3]==e][0]];vals[e]=totalu(row[7],row[8],row[4])
   self.E.add(ph(X[ids[0],:83]),vals,1/len(ee));gw=1./n
   for ii in ids:
    row=I[ii];v=np.array([totalu(row[7],bit,row[4])-totalu(row[7],row[8],row[4]) for bit in Y[ii]],'f');v[int(row[6])]=np.nan;self.treeF.append(X[ii]);self.treeV.append(v);self.treeW.append(gw/max(1,np.isfinite(v).sum()))
  self.arch_count=len(self.treeF);self.E.seal();self.newrule();self.start=Start(self.gen);self.M=nn.Sequential(nn.Linear(NX,56),nn.Tanh(),nn.Linear(56,40),nn.Tanh(),nn.Linear(40,63));self.OM=torch.optim.AdamW(self.M.parameters(),lr=.0015);self.D=Density(weights(self.M));self.fr=np.ones((7,7,5),float)
  probe=Belief(np.zeros(NX,'f'),np.arange(7),self.D,self.fr);nf=probe.features()[0].shape[1];self.SQ=nn.Sequential(nn.Linear(nf,32),nn.Tanh(),nn.Linear(32,3));self.OQ=torch.optim.AdamW(self.SQ.parameters(),lr=.0015);self.Q=Questioner();self.db=[];self.dbq=[];self.sizes=[];self.steps=0;self.newest=0;self.reviewed=0;self.adopted=0;self.hist=[];self.block=None
 def newrule(self):
  self.E.seal();self.gen=Generator(self.E.W.copy(),induce(np.stack(self.treeF),np.stack(self.treeV),self.treeW))
 def arbiter(self):self.S.seal();return Start(self.gen,self.S.W.copy(),'proposed')
 def ordinary_start(self):self.O.seal();return Start(self.gen,self.O.W.copy(),'ordinary_practice')
 def reading(self,x,c):return Belief(x,np.array(c),self.D,self.fr)
 def value(self,pre,y,w=1.,ordinary=False):
  if ordinary:self.O.add(sta(pre),y,w)
  self.S.add(sta(pre),y,w)
 def probe(self,X,a,v):
  y=np.full(4,np.nan,'f');y[a]=v;self.treeF.append(X.astype('f'));self.treeV.append(y);self.treeW.append(1.)
 def add(self,x,c,Y,B,fr):
  q,a,b=B.pairs,B.a,B.b;keep,p=B.all(Y[0],Y[1]);n,m,C=B.first(0,0,False);old,_=B.second(n,m,C,Y[1,n]-Y[1,0]);gain=Y[2,keep]-Y[2,old];ch=(keep!=old);assert np.all(gain[~ch]==0);F,_,_=B.features();self.dbq.append((F,gain.astype('f'),ch.astype('f')));self.db.append((x.astype('f'),np.asarray(c,'int8'),Y.astype('f')));self.sizes.append(len(q));self.newest+=1
  # One root contributes total mass one to the auxiliary response histogram, not 3x21 nominally independent experiments.
  for y in Y:
   for aa,bb in zip(a,b):
    d=int(y[aa]-y[bb]);fr[aa,bb,2+d]+=1/(3*len(a))
  return dict(counterbaseline=int(old),keep=keep.tolist(),nom=p.tolist(),changed=ch.tolist(),gain=gain.tolist())
 def train(self,n):
  if not self.db:return
  dev=np.array([(a,b) for a in range(7) for b in range(a)],int);a,b=dev.T;losses=[]
  for it in range(n):
   ids=self.r.integers(0,len(self.db),size=48);X,I,Y=map(np.stack,zip(*(self.db[i] for i in ids)));mask=torch.tensor((I[:,a]==a)&(I[:,b]==b));w=mask/mask.sum(1,keepdim=True);Y=torch.tensor(Y);D=self.M(torch.tensor(X)).view(-1,7,9);m=2*D[:,:,0].tanh();F=D[:,:,1:4].tanh();G=D[:,:,5:8].tanh();cv=(F[:,a]-F[:,b]).square().sum(-1)+nn.functional.softplus(D[:,a,4]-2)+nn.functional.softplus(D[:,b,4]-2)+.002;rv=(G[:,a]-G[:,b]).square().sum(-1)+nn.functional.softplus(D[:,a,8]-2)+nn.functional.softplus(D[:,b,8]-2)+.002
   yy=Y[:,:,a]-Y[:,:,b];mean=yy.mean(1);err=mean-(m[:,a]-m[:,b]);var=yy.var(1);fit=(err.square()+.45*(rv-var).square()+.45*(cv-(err.detach().square()-var/3)).square());loss=(fit*w).sum(1).mean()+.2*(Y.mean(1)-m).square().mean();self.OM.zero_grad();loss.backward();self.OM.step()
   F=[];dy=[];mv=[];ww=[];J=[]
   for j,i in enumerate(ids):
    ff,zz,mm=self.dbq[i];F.extend(ff);dy.extend(zz);mv.extend(mm);ww.extend([1./len(zz)]*len(zz));J.extend([j]*len(zz))
   z=self.SQ(torch.tensor(np.stack(F)));y=torch.tensor(dy,dtype=torch.float32);t=torch.tensor(mv,dtype=torch.float32);wq=torch.tensor(ww,dtype=torch.float32);seg=torch.tensor(J);pp=z[:,0].sigmoid();eff=2*z[:,1].tanh();pr=pp*eff;res=pr-y;mu=torch.zeros(len(ids)).scatter_add_(0,seg,res*wq);lq=((res-mu[seg]).square()*wq).sum()/len(ids)+.25*((eff-y).square()*t*wq).sum()/len(ids)+.20*(((pp-t).square())*wq).sum()/len(ids)+.15*((z[:,2]-y).square()*wq).sum()/len(ids)
   self.OQ.zero_grad();lq.backward();self.OQ.step();losses.append((float(loss.detach()),float(lq.detach())))
  self.D=Density(weights(self.M));self.Q=Questioner(weights(self.SQ));self.steps+=n;self.hist.append(np.mean(losses,0).tolist())
 def snap(self):return dict(start=self.start,generator=self.gen,moment=self.D,ask=self.Q,freq=self.fr.copy(),newest=self.newest,steps=self.steps,reviewed=self.reviewed,adopted=self.adopted,probe_frames=len(self.treeF)-self.arch_count)
