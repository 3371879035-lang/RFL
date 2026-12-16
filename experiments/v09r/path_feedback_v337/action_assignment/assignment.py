"""Keep the terminal multiset and the assignment of real consequences; omit common timing likelihood."""
from itertools import permutations
from collections import Counter
from math import factorial,log
import torch
PERMS=list(permutations(range(3)))
def repeated(x):return sum(log(factorial(k)) for k in Counter(tuple(i) for i in x).values())
def labels(rows,H):
    end=[];time=[];mask=[];ey=[];et=[]
    for r in rows:
        assert len(r["ys"])==3
        before=[bool(r["x"][8+g]) for g in range(2)]
        T=[[H if t==-1 else max(t,0) for t in ds] for ds in r["times"]]
        Y=[[int(bool(b&(1<<g))) for g in range(2)] for b in r["ys"]]
        end.append(Y);time.append(T);mask.append(before);ey.append(repeated(Y));et.append(repeated(T))
    return torch.tensor(end),torch.tensor(time),torch.tensor(mask),torch.tensor(ey),torch.tensor(et)
def ordered(pi,logp,classes,on):
    n,_,z,g,k=logp.shape
    vals=logp[:,:,None,:,:,:].expand(n,3,3,z,g,k).gather(-1,classes[:,None,:,None,:,None].expand(n,3,3,z,g,1)).squeeze(-1)
    vals=(vals*on[:,None,None,None,:]).sum(-1)
    return torch.logsumexp(pi[:,None,:]+torch.stack([vals[:,0,a]+vals[:,1,b]+vals[:,2,c] for a,b,c in PERMS],1),dim=-1)
def terms(pi,t,y,dt,on,ey,et):
    L=torch.stack((torch.logsumexp(t[...,:-1],-1),t[...,-1]),-1)
    yll=ordered(pi,L,y,on);tll=ordered(pi,t,dt,on)
    by=torch.logsumexp(yll,-1)-ey;bt=torch.logsumexp(tll,-1)-et
    common_end=-by;common_time=by-bt;assign=bt-tll[:,0]
    return common_end,common_time,assign,-yll[:,0],-tll[:,0]
