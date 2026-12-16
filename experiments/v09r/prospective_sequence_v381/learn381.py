"""Sequential consequence learners. No action uses the counterfactual state of its other early choice."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROLES=('ordinary','pooled','rfl')
def label(zp,z,g):
    zp,z,g=np.asarray(zp),np.asarray(z),np.asarray(g)
    return np.where((zp&~z)!=0,0,np.where((~zp&z&g)!=0,2,1)).astype(int)
def money(p):return p[...,2]-p[...,0]
def early(core,g):return np.c_[core,np.where(g==1,1.,-1.)].astype('f')
def frame(v):return np.c_[v[:,1:8]/6.,(v[:,8]&1)!=0,(v[:,8]&2)!=0,np.eye(4)[v[:,9]]]
def action(x1,flip,v,nat,local,a):
    r=np.arange(len(a));nom=v[:,9];act=np.where(a==0,nom,a-1);base=np.where(nat==0,nom,nat-1)
    return np.c_[x1,np.full(len(a),flip),frame(v),np.eye(4)[base],nat==0,np.eye(4)[act],a==0,a==nat,local[r,a],local[r,nat]].astype('f')
def group(g,flip,nat,a):return (((g==1).astype(int)*2+flip)*2+(a==nat).astype(int))*5+a
class Net:
    def __init__(self,indim,out,cfg,seed):
        torch.manual_seed(int(seed));h=cfg['width'];self.m=nn.Sequential(nn.Linear(indim,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,out));self.opt=torch.optim.Adam(self.m.parameters(),lr=cfg['lr']);self.out=out
        self.mem=[];self.steps=0;self.last_loss=None
    def push(self,x,y,w=None):self.mem.append((np.ascontiguousarray(x,dtype='f'),np.asarray(y,dtype='int64'),np.ones(len(x),dtype='f') if w is None else np.asarray(w,dtype='f')))
    def fit(self,indices):
        x,y,w=(torch.from_numpy(np.concatenate(v)) for v in zip(*self.mem));ls=[]
        for ix in indices:
            zz=self.m(x[ix]);tt=y[ix]
            if self.out==10:
                loss=(F.cross_entropy(zz[:,:3],tt[:,0],reduction='none')+F.cross_entropy(zz[:,3:6],tt[:,1],reduction='none')+F.cross_entropy(zz[:,6:],tt[:,2],reduction='none'))/3
            else:loss=F.cross_entropy(zz,tt,reduction='none')
            v=(w[ix]*loss).sum()/w[ix].sum();self.opt.zero_grad(set_to_none=True);v.backward();self.opt.step();ls.append(float(v.detach()));self.steps+=1
        self.last_loss=float(np.mean(ls))
    def pred(self,x):
        with torch.no_grad():
            u=self.m(torch.from_numpy(np.ascontiguousarray(x,dtype='f')))
            if self.out==10:return (torch.stack((u[:,:3].softmax(-1),u[:,3:6].softmax(-1)),1).numpy(),u[:,6:].softmax(-1).numpy())
            return u.softmax(-1).numpy()
    def count(self):return sum(len(x) for x,_,_ in self.mem)
    def snap(self):return {n:t.detach().numpy() for n,t in self.m.state_dict().items()}
def sample(cfg,n,i,w,t,k):
    r=np.random.default_rng(np.random.SeedSequence([cfg['lottery'],i,w,t,k]))
    return r.integers(n,size=(cfg['hist_steps'] if t==0 else cfg['steps_nn'],cfg['batch']))
class Memory:
    def __init__(self,table,cfg,i,ki,seed):
        x,y,b,w=(table[n] for n in ('x','label','group','weight'));self.h=Net(x.shape[1],3,cfg,seed);self.h.push(x,y,w);self.h.fit(sample(cfg,len(x),i,0,0,ki))
        global_ct=np.bincount(y,weights=w,minlength=3)+1.;base=global_ct/global_ct.sum();mass=np.broadcast_to(3*base,(40,3)).copy();np.add.at(mass,(b,y),w);self.pool=(mass/mass.sum(axis=1,keepdims=True)).astype('f')
    def refs(self,x,b):return {'ordinary':np.zeros((len(x),3),dtype='f'),'pooled':self.pool[b],'rfl':self.h.pred(x)}
def select_late(p,nat,nom,flip):
    v=money(p);ii=np.arange(len(nat));v[ii,nom+1]=-np.inf
    if not flip:v[ii,nat]=0.
    top=v.argmax(1);return np.where(v[ii,nat]>=v[ii,top],nat,top)
def select_early(p):return np.argmax(np.column_stack((np.zeros(len(p)),money(p))),axis=1)
