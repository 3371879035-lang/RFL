"""Frozen prediction-contrast representation for actual validation-memory transfer."""
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn

OLD = Path(__file__).resolve().parent.parent/'shared_reliability_program_v237'
spec = importlib.util.spec_from_file_location('v237_shared_program', OLD/'program.py')
previous = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = previous
spec.loader.exec_module(previous)
Config = previous.Config
weight_hash = previous.weight_hash


class TransferProgram(previous.SharedProgram):
    def __init__(self, config=Config(), time_constants=(4.,32.,128.),
                 error_time_constant=12., eta=24., shared_strength=1., reference_index=1):
        super().__init__(config,time_constants,error_time_constant,eta,shared_strength)
        self.reference_index = reference_index
        self.contrast = nn.Linear(self.experts,self.experts,bias=False)
        with torch.no_grad():
            self.contrast.weight.copy_(torch.eye(self.experts))
            self.contrast.weight[:,reference_index] -= 1.
        self.requires_grad_(False)
        self.eval()

    def profile(self, means):
        # (..., expert, joint_coordinate) -> (..., expert * joint_coordinate)
        return self.contrast(means.transpose(-1,-2)).transpose(-1,-2).flatten(-2)

    def credit_weights(self, profiles, identity, memory, mode):
        n = len(memory)
        ages = torch.arange(n-1,-1,-1,dtype=torch.float32)[:,None]
        g = torch.exp(-self.reliability_age(ages).flatten())[None,None,:]
        if mode == 'global_credit':
            return (g/g.sum(-1,keepdim=True)).expand(*profiles.shape[:-1],n)
        keys = memory.profiles
        if mode == 'profile_unlinked':
            keys = keys.roll(1,0)
        d = torch.cdist(profiles.flatten(0,1),keys,p=1).reshape(*profiles.shape[:-1],n)
        d = d*(self.config.distance_scale/self.experts)
        h = g*torch.exp(-d)*identity.T[None]
        remainder = g-h
        b = h+self.shared_strength/(self.shared_strength+remainder.sum(-1,keepdim=True))*remainder
        return b/b.sum(-1,keepdim=True)

    def read(self,distances,identity,memory,mode):
        ages = torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)[:,None]
        kernels = torch.exp(-distances)[self.expert_scope]*torch.exp(-self.age(ages).T)[:,None,:]
        denom = kernels @ identity+self.config.prior_mass
        means = torch.einsum('kqn,na,nd->kqad',kernels,identity,memory.atoms[1:])/denom[...,None]
        profiles = self.profile(means.permute(1,2,0,3))
        weights = self.credit_weights(profiles,identity,memory,mode)
        relative_errors = memory.errors-memory.errors[:,self.reference_index:self.reference_index+1]
        losses = weights @ relative_errors
        if mode == 'credit_off':
            losses = torch.zeros_like(losses)
        counts = self.equivalent_scope_counts(distances,identity)
        prior_divisor = counts[self.expert_scope].permute(1,2,0).log()
        allocation = (self.selection(losses)-prior_divisor).softmax(-1)
        coefficient = allocation.permute(2,0,1)/denom
        pooled = torch.einsum('kqn,kqa->qan',kernels,coefficient)*identity.T[None]
        return pooled,allocation,losses,counts,kernels,denom

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='profile_transfer'):
        result = super().forward(observation,goal,memory,mode)
        result['profile'] = self.profile(result['joint_prediction'].permute(1,0,2))
        return result


class TransferMemory(previous.ConditionalMemory):
    def __init__(self,net):
        super().__init__(net)
        c = net.config
        self.profiles = torch.empty(0,net.experts*(c.outcomes+c.observation_dim+1))

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        inserted = super().observe(event_id,source,action,feedback,next_observation,terminal,prediction)
        if inserted:
            self.profiles = torch.cat((self.profiles,prediction['profile'][action][None]))
        return inserted


def save_model(net,path):
    with open(path,'xb') as f:
        torch.save(dict(config=asdict(net.config),time_constants=net.time_constants,
                        error_time_constant=net.error_time_constant,eta=net.eta,
                        shared_strength=float(net.shared_strength),reference_index=net.reference_index,
                        state_dict=net.state_dict()),f)


def load_model(path):
    d = torch.load(path,map_location='cpu',weights_only=True)
    net = TransferProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],
                          d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict'])
    return net
