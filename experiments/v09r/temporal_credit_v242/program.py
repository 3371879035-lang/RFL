"""Frozen temporal credit and conditional transfer-credit factorization."""
import importlib.util
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v241_temporal_parent',HERE.parent/'joint_context_prior_v241'/'program.py')
previous=importlib.util.module_from_spec(spec); sys.modules[spec.name]=previous; spec.loader.exec_module(previous)
Config=previous.Config
weight_hash=previous.weight_hash
save_model=previous.save_model
TemporalMemory=previous.JointMemory


class TemporalProgram(previous.JointContextProgram):
    def factor_allocation(self,losses,counts,time_losses):
        scopes=len(self.masks); times=len(self.time_constants)
        relative=losses.reshape(*losses.shape[:-1],scopes,times)
        relative=relative-relative[...,:1,:]
        scope_logits=-self.eta*relative-counts.permute(1,2,0)[...,None].log()
        conditional=scope_logits.softmax(-2)
        temporal=(-self.eta*time_losses).softmax(-1)
        return (conditional*temporal[...,None,:]).flatten(-2)

    def read_joint(self,distances,identity,memory,mode):
        if mode=='joint_prior_outcome':
            return super().read_joint(distances,identity,memory,mode)
        distribution=self.candidate_distributions(distances,identity,memory,mode)
        profiles=self.profile((distribution@memory.atoms).permute(1,2,0,3))
        weights=self.credit_weights(profiles,identity,memory,'profile_transfer')
        errors=memory.outcome_errors-memory.outcome_errors[:,self.reference_index:self.reference_index+1]
        losses=weights@errors
        times=len(self.time_constants)
        if mode=='factor_global':
            ages=torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)[:,None]
            g=torch.exp(-self.reliability_age(ages).flatten()); g=g/g.sum()
            time_losses=(g@errors[:,:times]).expand(*losses.shape[:-1],times)
        else:
            time_losses=losses[...,:times]
        counts=self.multiplicities(distances,identity,mode)
        allocation=self.factor_allocation(losses,counts,time_losses)
        pooled=torch.einsum('qak,kqan->qan',allocation,distribution[...,1:])
        return pooled,allocation,losses,counts,distribution,profiles

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='factor_profile'):
        result=super().forward(observation,goal,memory,mode)
        result['temporal_allocation']=result['allocation'].reshape(
            self.config.actions,len(self.masks),len(self.time_constants)).sum(-2)
        return result


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=TemporalProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']); return net
