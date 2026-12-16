"""Readout of a frozen four-choice encoder. This module sees no simulator/world labels."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
V251=HERE.parent/"learning_opportunity_v251"
sys.path.insert(0,str(V251))
from ancestor import frozen,core,copy_memory

def partitions(prefix=(0,)):
    if len(prefix)==4:
        yield prefix
    else:
        for x in range(max(prefix)+2):
            yield from partitions(prefix+(x,))

def genuine(p):
    i_only=(p[0]==p[1] and p[2]==p[3])
    j_only=(p[0]==p[2] and p[1]==p[3])
    return not (i_only or j_only)

class SharingNet(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.encoder=frozen()
        if mode=="independent_cells": shapes=[(0,1,2,3)]
        elif mode=="learn_sharing": shapes=[p for p in partitions() if genuine(p)]
        else: raise ValueError(mode)
        cols=[np.zeros(29)]
        for i in range(4):
            c=np.zeros(29); c[1+i]=1; cols.append(c)
        for k,_ in enumerate(combinations(range(4),2)):
            for pattern in shapes:
                c=np.zeros(29);c[5+k*4:9+k*4]=pattern;cols.append(c)
        self.register_buffer("group_readout",torch.from_numpy(np.stack(cols,axis=1)))
        self.register_buffer("prior",torch.tensor([1/3]+[1/12]*4+[1/(18*len(shapes))]*(6*len(shapes)),dtype=torch.float64))
        self.eval()

    def forward(self,x):
        return self.encoder(x)@self.group_readout

class CellMemory(core.FactorMemory):
    # Same exact outcome-update and prediction as the old network. Only group capacity changes.
    def __init__(self,net):
        super().__init__(net)
        self.n=np.zeros((len(self.h),4),dtype=np.int64)
        self.s=self.n.copy()

def make(name):
    if name=="old":
        n=frozen()
        return n,core.FactorMemory(n)
    n=SharingNet(name)
    return n,CellMemory(n)

def predictive_applicability(mem):
    w=mem.prediction()[0]
    return np.einsum("abh,h->ab",mem.b[:,None,:]==mem.b[None,:,:],w)
