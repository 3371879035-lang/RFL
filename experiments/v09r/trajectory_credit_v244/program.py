"""Completed real-episode credit for a frozen handwritten feedback network."""
import importlib.util
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v243_trajectory_parent',HERE.parent/'mean_temporal_credit_v243'/'program.py')
previous=importlib.util.module_from_spec(spec); sys.modules[spec.name]=previous; spec.loader.exec_module(previous)
Config=previous.Config; weight_hash=previous.weight_hash; save_model=previous.save_model


class TrajectoryProgram(previous.MeanTemporalProgram):
    def trajectory_weights(self,profiles,memory):
        indices=memory.credit_indices
        ages=(len(memory)-1-indices).float()[:,None]
        g=(torch.exp(-self.reliability_age(ages).flatten())*memory.credit_mass)[None,None]
        keys=memory.profiles[indices]
        distance=torch.cdist(profiles.flatten(0,1),keys,p=1).reshape(*profiles.shape[:-1],len(indices))
        distance*=self.config.distance_scale/self.experts
        same_action=memory.action[indices].T[None]
        h=g*torch.exp(-distance)*same_action; remainder=g-h
        b=h+self.shared_strength/(self.shared_strength+remainder.sum(-1,keepdim=True))*remainder
        return b/b.sum(-1,keepdim=True)

    def read_joint(self,distances,identity,memory,mode):
        if mode=='mean_profile': return super().read_joint(distances,identity,memory,mode)
        distribution=self.candidate_distributions(distances,identity,memory,mode)
        profiles=self.profile((distribution@memory.atoms).permute(1,2,0,3))
        weights=self.credit_weights(profiles,identity,memory,'profile_transfer')
        errors=memory.outcome_errors-memory.outcome_errors[:,self.reference_index:self.reference_index+1]
        losses=weights@errors
        times=len(self.time_constants)
        if len(memory.credit_indices):
            credits=memory.credit_path if mode=='episode_path' else memory.credit_step
            relative=credits[:,:times]-credits[:,self.reference_index:self.reference_index+1]
            time_losses=self.trajectory_weights(profiles,memory)@relative
        else:
            time_losses=torch.zeros(*losses.shape[:-1],times)
        counts=self.multiplicities(distances,identity,mode)
        allocation=self.factor_allocation(losses,counts,time_losses)
        pooled=torch.einsum('qak,kqan->qan',allocation,distribution[...,1:])
        return pooled,allocation,losses,counts,distribution,profiles

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='episode_path'):
        result=super().forward(observation,goal,memory,mode)
        result['completed_episodes_before']=len(memory.episode_credits)
        result['credit_rows_before']=len(memory.credit_indices)
        return result


class TrajectoryMemory(previous.MeanMemory):
    def __init__(self,net):
        super().__init__(net)
        self.episode_start=0
        self.credit_indices=torch.empty(0,dtype=torch.long)
        self.credit_mass=torch.empty(0)
        self.credit_step=torch.empty(0,net.experts)
        self.credit_path=torch.empty(0,net.experts)
        self.episode_credits=[]
        self.last_episode_credit=None

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        inserted=super().observe(event_id,source,action,feedback,next_observation,terminal,prediction)
        self.last_episode_credit=None
        if inserted and terminal:
            start,end=self.episode_start,len(self)
            errors=self.mean_errors[start:end]
            total=torch.zeros(self.net.experts); horizon=0.; path=[]; horizons=[]
            for error in errors.flip(0):
                total=error+self.net.config.discount*total
                horizon=1+self.net.config.discount*horizon
                path.append(total/horizon); horizons.append(horizon)
            path=torch.stack(path[::-1]); horizons=horizons[::-1]
            indices=torch.arange(start,end); mass=torch.full((end-start,),1/(end-start))
            self.credit_indices=torch.cat((self.credit_indices,indices))
            self.credit_mass=torch.cat((self.credit_mass,mass))
            self.credit_step=torch.cat((self.credit_step,errors))
            self.credit_path=torch.cat((self.credit_path,path))
            record=dict(start=start,end=end,event_ids=[r['id'] for r in self.rows[start:end]],
                prefix_mass=mass.tolist(),horizons=horizons,step_errors=errors.tolist(),path_errors=path.tolist())
            self.episode_credits.append(record); self.last_episode_credit=record
            self.episode_start=end
        return inserted


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=TrajectoryProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']); return net
