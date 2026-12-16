"""Frozen task-consequence projection and real prequential scoring."""
from dataclasses import asdict
import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch import nn

OLD=Path(__file__).resolve().parent.parent/'transfer_credit_program_v238'
spec=importlib.util.spec_from_file_location('v238_transfer_program',OLD/'program.py')
previous=importlib.util.module_from_spec(spec); sys.modules[spec.name]=previous
spec.loader.exec_module(previous)
Config=previous.Config
weight_hash=previous.weight_hash
ConditionalMemory=previous.previous.ConditionalMemory


class ConsequenceProgram(previous.TransferProgram):
    def __init__(self,config=Config(),time_constants=(4.,32.,128.),error_time_constant=12.,
                 eta=24.,shared_strength=1.,reference_index=1):
        super().__init__(config,time_constants,error_time_constant,eta,shared_strength,reference_index)
        width=config.actions*config.outcomes
        self.continuation_encoder=nn.Linear(width,width,bias=False)
        with torch.no_grad():
            self.continuation_encoder.weight.copy_(torch.eye(width)/math.sqrt(width))
        self.requires_grad_(False); self.eval()

    def probe(self,queries,memory):
        c=self.config
        if not len(memory):
            return torch.zeros(len(queries),c.actions*c.outcomes)
        ages=torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)
        d=self.distances(queries,memory.source)[0]
        kernel=torch.exp(-d-ages[None]/self.time_constants[self.reference_index%len(self.time_constants)])
        denominator=kernel@memory.action+c.prior_mass
        means=torch.einsum('qn,na,nf->qaf',kernel,memory.action,memory.feedback)/denominator[...,None]
        return means.flatten(1)

    def task_atoms(self,feedback,next_observations,terminal,memory):
        c=self.config
        continuation=torch.zeros(len(feedback),c.actions*c.outcomes)
        live=terminal==0
        continuation[live]=self.continuation_encoder(self.probe(next_observations[live],memory))
        return torch.cat((feedback/math.sqrt(c.outcomes),continuation,terminal[:,None]),1)

    def read_task(self,distances,identity,memory,task_atoms,mode):
        ages=torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)[:,None]
        kernels=torch.exp(-distances)[self.expert_scope]*torch.exp(-self.age(ages).T)[:,None,:]
        denom=kernels@identity+self.config.prior_mass
        profile_atoms=task_atoms if mode in ('task_profile','task_both') else memory.atoms
        means=torch.einsum('kqn,na,nd->kqad',kernels,identity,profile_atoms[1:])/denom[...,None]
        profiles=self.profile(means.permute(1,2,0,3))
        weights=self.credit_weights(profiles,identity,memory,'profile_transfer')
        if mode=='outcome_score': errors=memory.outcome_errors
        elif mode in ('task_score','task_both'): errors=memory.task_errors
        else: errors=memory.errors
        relative=errors-errors[:,self.reference_index:self.reference_index+1]
        losses=weights@relative
        counts=self.equivalent_scope_counts(distances,identity)
        allocation=(self.selection(losses)-counts[self.expert_scope].permute(1,2,0).log()).softmax(-1)
        pooled=torch.einsum('kqn,kqa->qan',kernels,allocation.permute(2,0,1)/denom)*identity.T[None]
        return pooled,allocation,losses,counts,kernels,denom

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='task_both'):
        c=self.config; width=c.outcomes+c.actions*c.outcomes+1
        x=torch.as_tensor(observation,dtype=torch.float32).reshape(1,-1)
        g=torch.as_tensor(goal,dtype=torch.float32)
        if not len(memory):
            result=super().forward(observation,goal,memory,'profile_transfer')
            result['mode']=mode
            result['task_atoms']=torch.zeros(1,width)
            result['task_prediction']=torch.zeros(self.experts,c.actions,width)
            if mode in ('task_profile','task_both'):
                result['profile']=torch.zeros(c.actions,self.experts*width)
            return result
        task_atoms=torch.cat((torch.zeros(1,width),self.task_atoms(memory.feedback,memory.raw_next,
                              memory.atoms[1:,-1],memory)),0)
        identity=memory.action@self.action_match.weight[0]@self.action_basis.T
        distances=torch.cat((self.distances(x,memory.source),memory.successor_distances),1)
        pooled,allocation,losses,counts,kernels,denom=self.read_task(distances,identity,memory,task_atoms,mode)
        reward=self.goal_readout(memory.feedback,g.expand_as(memory.feedback)).flatten()
        values=reward
        for _ in range(c.depth-1):
            if len(memory.live_indices):
                next_q=pooled[1:]@values
                update=self.backup(torch.stack((reward[memory.live_indices],next_q.max(-1).values),-1)).flatten()
                values=reward.clone(); values[memory.live_indices]=update
        q=pooled[0]@values
        probabilities=(1-c.exploration)*self.policy_scale(q[:,None]).flatten().softmax(-1)+c.exploration/c.actions
        atom=kernels[:,0,None,:]*identity.T[None]/denom[:,0,:,None]
        unknown=c.prior_mass/denom[:,0,:]
        distribution=torch.cat((unknown[:,:,None],atom),-1)
        joint_prediction=distribution@memory.atoms
        task_prediction=distribution@task_atoms
        means=task_prediction if mode in ('task_profile','task_both') else joint_prediction
        return dict(q=q,probabilities=probabilities,outcome_mean=pooled[0]@memory.feedback,
                    allocation=allocation[0],loss_state=losses[0],scope_multiplicity=counts[:,0],
                    expert_distribution=distribution,joint_prediction=joint_prediction,
                    task_prediction=task_prediction,task_atoms=task_atoms,
                    profile=self.profile(means.permute(1,0,2)),
                    unknown_mass=(allocation[0]*unknown.T).sum(-1),mode=mode,memory_size=len(memory))


class ConsequenceMemory(ConditionalMemory):
    def __init__(self,net,mode='task_both'):
        super().__init__(net)
        c=net.config
        width=c.outcomes+c.actions*c.outcomes+1 if mode in ('task_profile','task_both') else c.outcomes+c.observation_dim+1
        self.profiles=torch.empty(0,net.experts*width)
        self.raw_next=torch.empty(0,c.observation_dim)
        self.outcome_errors=torch.empty(0,net.experts)
        self.task_errors=torch.empty(0,net.experts)
        self.last_scores=None

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        # Both forecast atoms and observed-event projection use only pre-event facts.
        nxt=torch.as_tensor(next_observation,dtype=torch.float32)[None]
        f=torch.as_tensor(feedback,dtype=torch.float32)[None]
        actual=self.net.task_atoms(f,nxt,torch.tensor([float(terminal)]),self)[0]
        atoms=prediction['task_atoms']
        distribution=prediction['expert_distribution'][:,action]
        pair=torch.linalg.vector_norm(atoms[:,None]-atoms[None,:],dim=-1)
        task=self.net.energy(distribution,atoms,pair,actual)
        columns=list(range(self.net.config.outcomes))+[atoms.shape[1]-1]
        oa=atoms[:,columns]; oy=actual[columns]
        opair=torch.linalg.vector_norm(oa[:,None]-oa[None,:],dim=-1)
        outcome=self.net.energy(distribution,oa,opair,oy)
        inserted=super().observe(event_id,source,action,feedback,next_observation,terminal,prediction)
        if inserted:
            self.task_errors=torch.cat((self.task_errors,task[0][None]))
            self.outcome_errors=torch.cat((self.outcome_errors,outcome[0][None]))
            self.profiles=torch.cat((self.profiles,prediction['profile'][action][None]))
            self.raw_next=torch.cat((self.raw_next,nxt))
            def details(score):
                return dict(error=score[0].tolist(),distance_to_actual=score[1].tolist(),pair_distance=score[2].tolist(),
                            forecast_memory_size=prediction['memory_size'])
            self.last_scores=dict(joint=self.last_score,task=details(task),outcome=details(outcome),
                                  actual_task_projection=actual.tolist())
        return inserted


def save_model(net,path):
    with open(path,'xb') as f:
        torch.save(dict(config=asdict(net.config),time_constants=net.time_constants,
                        error_time_constant=net.error_time_constant,eta=net.eta,
                        shared_strength=float(net.shared_strength),reference_index=net.reference_index,
                        state_dict=net.state_dict()),f)


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=ConsequenceProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],
                           d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']); return net
