"""Predict the consequence of a real alternative to the full learning update; never multiply labels by the number of explanations."""
import numpy as np
import torch
from torch import nn
from rfl_challenging_consensus_v361 import adapt,soft
V=np.array([-1.,0.,1.]);BASE=41;GEOM=18;WIDTH=215
def inventory(wave):
    n=len(wave);tasks={}
    def add(js,k):
        idx=tuple(int(v) for v in js)
        if idx:tasks[idx]=tasks.get(idx,0)|k
    for j in range(n):add([j],1)
    for w in np.unique(wave):
        ix=np.flatnonzero(wave==w)
        for j in range(0,len(ix)-1,2):add(ix[j:j+2],2)
    for w in np.unique(wave):add(np.flatnonzero(wave==w),4)
    masks=np.zeros((len(tasks),n),bool)
    for t,ix in enumerate(tasks):masks[t,list(ix)]=True
    return masks,np.asarray(list(tasks.values()),'i1')
def refits(H,reg):
    h,l,y=H['h'],H['l'],H['y'];masks,kind=inventory(H['wave']);ws=[];peak=0.
    for mask in masks:
        use=~mask;W,_=adapt(h[use],l[use],y[use],reg)
        grad=h[use].T@(soft(l[use]+h[use]@W)-np.eye(3)[y[use]+1])+reg*W
        err=float(abs(grad).max());peak=max(peak,err);assert err<1e-4+3e-7*len(y)
        ws.append(W)
    mats=np.stack(ws);return dict(mask=masks,kind=kind,Ws=mats,vec=mats@V,peak=np.array(peak))
def bindings(y):
    ix=np.arange(len(y))
    for v in (-1,0,1):
        z=np.flatnonzero(y==v);ix[z]=np.roll(z,1)
    return ix
def observable(H,B,hr,m0,xr,swap=False):
    # Reducer alternatives represent real entire refits, not independent votes on truth.
    m=m0+hr@(H['W']@V);f=m>0;ms=m0[:,None]+hr@B['vec'].T
    disagree=(ms>0)!=f[:,None];orient=1-2*f.astype(int);push=(ms-m[:,None])*orient[:,None]
    dx=H['x'];dy=H['y'];out=[]
    p=bindings(dy) if swap else np.arange(len(dy));oh=np.eye(3)[dy+1]
    base=np.column_stack((xr,np.tanh(m0/3),np.tanh(m/3),2*f.astype(int)-1,np.full(len(m),np.log1p(len(dy))/5)))
    parts=[]
    for mode in (1,2,4):
        ids=(B['kind']&mode)!=0;vals=np.tanh(push[:,ids]);fl=disagree[:,ids]
        parts.append(np.column_stack((fl.mean(1),vals.mean(1),abs(vals).mean(1),vals.max(1),vals.min(1),vals.std(1))) if ids.any() else np.zeros((len(m),6)))
    for types in (1,6):
        ix=(B['kind']&types)!=0
        # deduplicate a ticket present in multiple reversing group hypotheses at this receiver
        members=(disagree[:,ix].astype('f')@B['mask'][ix].astype('f'))>0
        n=members.sum(1);mix=members.astype('f')/np.maximum(1,n)[:,None];ctx=mix@dx[p]
        out.append(np.column_stack((ctx,ctx*xr,mix@oh,(n>0).astype('f'))))
    X=np.column_stack((base,*parts,*out)).astype('f');assert X.shape==(len(xr),WIDTH)
    return X,m,ms,disagree
def interactions(B,ms,m,y):
    f=m>0;af=ms>0;yt=np.asarray(y,int);stats=dict(pair_readouts=0,nonadditive=0,both_singles_stay_pair_moves=0,
        group_only_single_pair_nonneutral=0,pair_only_better_than_full=0,pair_only_worse_than_full=0)
    singleton={int(np.flatnonzero(mask)[0]):i for i,(mask,k) in enumerate(zip(B['mask'],B['kind'])) if k&1}
    for pp in np.flatnonzero(B['kind']&2):
        a,b=np.flatnonzero(B['mask'][pp]);aa=af[:,singleton[int(a)]];bb=af[:,singleton[int(b)]];ab=af[:,pp]
        nonadd=f.astype(int)-aa.astype(int)-bb.astype(int)+ab.astype(int)
        hidden=(aa==f)&(bb==f)&(ab!=f);v=(ab.astype(int)-f.astype(int))*yt
        for k,n in [('pair_readouts',len(y)),('nonadditive',np.count_nonzero(nonadd*yt)),('both_singles_stay_pair_moves',hidden.sum()),
            ('group_only_single_pair_nonneutral',(hidden&(v!=0)).sum()),('pair_only_better_than_full',(hidden&(v>0)).sum()),('pair_only_worse_than_full',(hidden&(v<0)).sum())]:stats[k]+=int(n)
    return stats
def view(X,mode):
    if mode=='F':return X
    cut=BASE if mode=='R' else BASE+GEOM
    z=X.clone();z[:,cut:]=0;return z
class SwitchNet(nn.Module):
    def __init__(self,hidden=64):
        super().__init__();self.layers=nn.Sequential(nn.Linear(WIDTH,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,3))
    def forward(self,x,mode):return self.layers(view(x,mode))
@torch.no_grad()
def signed(net,X,mode):
    prob=net(torch.from_numpy(X),mode).softmax(1).numpy();return (prob[:,2]-prob[:,0]).astype('d')
def best(relative,masks,valid=None):
    # -1 stands for full history; never prefer an edit to a tie with full
    ids=np.arange(len(relative)) if valid is None else np.flatnonzero(valid)
    j=min(ids,key=lambda i:(-int(relative[i]),int(masks[i].sum()),int(i))) if len(ids) else -1
    return int(j) if j>=0 and relative[j]>0 else -1
