"""Factual mean error for time credit; distributional error for transfer scope."""
import importlib.util
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v242_mean_parent',HERE.parent/'temporal_credit_v242'/'program.py')
previous=importlib.util.module_from_spec(spec); sys.modules[spec.name]=previous; spec.loader.exec_module(previous)
Config=previous.Config; weight_hash=previous.weight_hash; save_model=previous.save_model


class MeanTemporalProgram(previous.TemporalProgram):
    def read_joint(self,distances,identity,memory,mode):
        if mode!='mean_profile':
            return super().read_joint(distances,identity,memory,mode)
        distribution=self.candidate_distributions(distances,identity,memory,mode)
        profiles=self.profile((distribution@memory.atoms).permute(1,2,0,3))
        weights=self.credit_weights(profiles,identity,memory,'profile_transfer')
        errors=memory.outcome_errors-memory.outcome_errors[:,self.reference_index:self.reference_index+1]
        losses=weights@errors
        time_errors=memory.mean_errors[:,:len(self.time_constants)]
        time_errors=time_errors-memory.mean_errors[:,self.reference_index:self.reference_index+1]
        time_losses=weights@time_errors
        counts=self.multiplicities(distances,identity,mode)
        allocation=self.factor_allocation(losses,counts,time_losses)
        pooled=torch.einsum('qak,kqan->qan',allocation,distribution[...,1:])
        return pooled,allocation,losses,counts,distribution,profiles

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='mean_profile'):
        return super().forward(observation,goal,memory,mode)


class MeanMemory(previous.TemporalMemory):
    def __init__(self,net):
        super().__init__(net)
        self.mean_errors=torch.empty(0,net.experts)
        self.last_mean_score=None

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        f=self.net.config.outcomes
        means=prediction['joint_prediction'][:,action,:f]*(f**.5)
        error=(means-torch.as_tensor(feedback,dtype=torch.float32)).square().mean(-1)
        inserted=super().observe(event_id,source,action,feedback,next_observation,terminal,prediction)
        if inserted:
            self.mean_errors=torch.cat((self.mean_errors,error[None]))
            self.last_mean_score=dict(error=error.tolist(),forecast_memory_size=prediction['memory_size'])
        return inserted


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=MeanTemporalProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']); return net
