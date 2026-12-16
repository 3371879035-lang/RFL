"""Use a trained temporal policy without a route bank or a terminal label.
The existing host supplies its original public t1 core and, only after actually
taking this early choice, the reached observation and its frozen local forecast.
This module opens no simulator, alternate timeline, or feedback log.
"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from learn381 import action,group,early,select_late,select_early
def tensors(path,prefix):
    with np.load(path) as f:return {k[len(prefix):]:torch.from_numpy(f[k]) for k in f.files if k.startswith(prefix) and k[len(prefix):] in {f'{j}.{v}' for j in (0,2,4) for v in ('weight','bias')}}
def forward(w,x,stage1=False):
    with torch.no_grad():
        a=torch.from_numpy(np.ascontiguousarray(x,dtype='f'))
        for j in (0,2,4):
            a=F.linear(a,w[str(j)+'.weight'],w[str(j)+'.bias'])
            if j!=4:a=F.silu(a)
        if stage1:return torch.stack([a[:,:3].softmax(-1),a[:,3:6].softmax(-1)],1).numpy(),a[:,6:].softmax(-1).numpy()
        return a.softmax(-1).numpy()
class TemporalPolicy:
    def __init__(self,source_dir,origin,role='rfl'):
        d=Path(source_dir);pre=f'{origin}_{role}_';self.role=role;self.adopted=json.loads((d/'adopt.json').read_bytes())[pre[:-1]]
        self.at1=tensors(d/'early_frozen.npz',pre);self.at2=tensors(d/'late_frozen.npz',pre)
        if role!='ordinary':
            with np.load(d/'memory_frozen.npz') as f:self.pool=f[origin+'_pool']
        if role=='rfl':self.book=tensors(d/'memory_frozen.npz',origin+'_hist_')
    def begin(self,public_core,goal,*,candidate=False):
        x=early(public_core,goal);p,parent=forward(self.at1,x,True);proposal=select_early(p)
        cmd=proposal if self.adopted or candidate else np.zeros(len(x),int)
        return dict(x=x,goal=np.asarray(goal),command=cmd,early_offer=public_core[:,43].astype(int)^(cmd==2).astype(int),conditional_p=p,parent_p=parent)
    def respond(self,plan,reached,branch_natural,branch_forecast):
        x=plan['x'];g=plan['goal'];cmd=plan['command'];out=np.asarray(branch_natural).copy()
        for flip in (0,1):
            use=np.flatnonzero(cmd==flip+1)
            if not len(use):continue
            ob=reached[use];nat=branch_natural[use];local=branch_forecast[use];qs=[]
            for a in range(5):
                aa=np.full(len(use),a);f=action(x[use],flip,ob,nat,local,aa)
                if self.role=='rfl':ref=forward(self.book,f)
                elif self.role=='pooled':ref=self.pool[group(g[use],flip,nat,aa)]
                else:ref=np.zeros((len(use),3),np.float32)
                qs.append(forward(self.at2,np.c_[f,ref]))
            out[use]=select_late(np.stack(qs,1),nat,ob[:,9],flip)
        return out
