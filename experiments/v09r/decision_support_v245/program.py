"""Compositional applicability scopes, using the existing frozen operators."""
import importlib.util
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v244_combination_parent',HERE.parent/'trajectory_credit_v244'/'program.py')
previous=importlib.util.module_from_spec(spec);sys.modules[spec.name]=previous;spec.loader.exec_module(previous)
Config=previous.Config;weight_hash=previous.weight_hash;save_model=previous.save_model
CombinationMemory=previous.TrajectoryMemory


class CombinationProgram(previous.TrajectoryProgram):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        d=self.config.observation_dim
        masks=self.masks.tolist()
        for bits in range(2**d):
            mask=[float((bits>>i)&1) for i in range(d)]
            if mask not in masks: masks.append(mask)
        self.masks=torch.tensor(masks)
        self.experts=len(masks)*len(self.time_constants)
        self.expert_scope=torch.arange(len(masks)).repeat_interleave(len(self.time_constants))
        self.expert_age=torch.arange(len(self.time_constants)).repeat(len(masks))

    def distances(self,queries,sources):
        q=queries[:,None,:].expand(-1,len(sources),-1)
        s=sources[None,:,:].expand(len(queries),-1,-1)
        delta=F.relu(self.difference(torch.cat((q,s),-1)))
        d=self.config.observation_dim
        return (self.scope_distance.weight[0,0]*torch.einsum('qnd,sd->sqn',delta[...,:d]+delta[...,d:],self.masks))

    def profile(self,means):
        return (means-means[...,self.reference_index:self.reference_index+1,:]).flatten(-2)

    def candidate_distributions(self,distances,identity,memory,mode):
        alpha=self.config.prior_mass
        ages=torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)
        rates=self.age.weight[:len(self.time_constants),0][self.expert_age]
        freshness=torch.exp(-rates[:,None,None]*ages[None,None,:])
        scope=torch.exp(-distances)[self.expert_scope]
        local=torch.exp(-distances[0])[None]
        direct=local*freshness
        remainder=(1-local)*scope*freshness*(self.expert_scope!=0)[:,None,None]
        dm=direct@identity; rm=remainder@identity
        match=identity.T[None,None]
        atoms=direct[:,:,None]*match/(dm+alpha)[...,None]
        atoms=atoms+(alpha/(dm+alpha))[...,None]*remainder[:,:,None]*match/(rm+alpha)[...,None]
        unknown=alpha/(dm+alpha)*alpha/(rm+alpha)
        return torch.cat((unknown[...,None],atoms),-1)


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=CombinationProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']);return net
