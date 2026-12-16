"""Shared and conditional use of actual error rows; neural parameters frozen."""
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn

OLD = Path(__file__).resolve().parent.parent/'conditional_transition_program_v236'
spec = importlib.util.spec_from_file_location('v236_joint_program',OLD/'program.py')
previous = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = previous
spec.loader.exec_module(previous)
Config = previous.Config
ConditionalMemory = previous.ConditionalMemory
weight_hash = previous.weight_hash


class SharedProgram(previous.ConditionalProgram):
    def __init__(self,config=Config(),time_constants=(4.,32.,128.),error_time_constant=12.,eta=24.,shared_strength=1.):
        super().__init__(config,time_constants,error_time_constant,eta)
        self.shared_strength = nn.Parameter(torch.tensor(float(shared_strength)),requires_grad=False)

    def evidence_weights(self,distances,identity,mode):
        n = identity.shape[0]
        ages = torch.arange(n-1,-1,-1,dtype=torch.float32)[:,None]
        g = torch.exp(-self.reliability_age(ages).flatten())[None,None,:]
        h = g*torch.exp(-distances[0])[:,None,:]*identity.T[None]
        local_mass = h.sum(-1,keepdim=True)
        if mode == 'shared_local':
            complement = g-h
            remainder_mass = complement.sum(-1,keepdim=True)
            factor = self.shared_strength/(self.shared_strength+remainder_mass)
            b = h+factor*complement
        else:
            # A normalized local-only control has no observational score for an
            # unseen action. Its equal-zero cold state is explicit in MATH.md.
            local = h/(local_mass+(local_mass == 0).float())
            if mode == 'local_normalized':
                return local
            b = .5*(local+g/g.sum(-1,keepdim=True))
        return b/b.sum(-1,keepdim=True)

    def read(self,distances,identity,memory,mode):
        c = self.config
        weights = self.evidence_weights(distances,identity,mode)
        losses = weights @ memory.errors
        counts = self.equivalent_scope_counts(distances,identity)
        prior_divisor = counts[self.expert_scope].permute(1,2,0).log()
        allocation = (self.selection(losses)-prior_divisor).softmax(-1)
        ages = torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)[:,None]
        kernels = torch.exp(-distances)[self.expert_scope]*torch.exp(-self.age(ages).T)[:,None,:]
        denom = kernels @ identity+c.prior_mass
        coefficient = allocation.permute(2,0,1)/denom
        pooled = torch.einsum('kqn,kqa->qan',kernels,coefficient)*identity.T[None]
        return pooled,allocation,losses,counts,kernels,denom

    def forward(self,observation,goal,memory,mode='shared_local'):
        return super().forward(observation,goal,memory,mode)


def save_model(net,path):
    with open(path,'xb') as f:
        torch.save(dict(config=asdict(net.config),time_constants=net.time_constants,
                        error_time_constant=net.error_time_constant,eta=net.eta,
                        shared_strength=float(net.shared_strength),state_dict=net.state_dict()),f)


def load_model(path):
    d = torch.load(path,map_location='cpu',weights_only=True)
    net = SharedProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'])
    net.load_state_dict(d['state_dict'])
    return net
