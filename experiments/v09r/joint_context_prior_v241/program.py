"""Frozen joint-condition likelihood with an empirical cross-context prior."""
import importlib.util
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('v238_joint_context_parent',ROOT/'transfer_credit_program_v238'/'program.py')
previous=importlib.util.module_from_spec(spec); sys.modules[spec.name]=previous; spec.loader.exec_module(previous)
spec=importlib.util.spec_from_file_location('v239_flat_control',ROOT/'consequence_score_v239'/'program.py')
flat_control=importlib.util.module_from_spec(spec); sys.modules[spec.name]=flat_control; spec.loader.exec_module(flat_control)
Config=previous.Config; weight_hash=previous.weight_hash; save_model=previous.save_model


class JointContextProgram(previous.TransferProgram):
    def multiplicities(self,distances,identity,mode):
        if mode in ('flat_joint','flat_outcome','full_outcome'):
            return self.equivalent_scope_counts(distances,identity)
        # Equal shared residuals, not merely equal original scope distances.
        active=distances[0]>0
        equal=(distances[:,None]==distances[None,:]) | (~active)[None,None]
        equal[0,1:]=~active
        equal[1:,0]=~active
        return (((~equal).float()@identity)==0).sum(0).float()

    def candidate_distributions(self,distances,identity,memory,mode):
        n=len(memory); alpha=self.config.prior_mass
        ages=torch.arange(n-1,-1,-1,dtype=torch.float32)[:,None]
        freshness=torch.exp(-self.age(ages).T)[:,None,:]
        scope=torch.exp(-distances)[self.expert_scope]
        match=identity.T[None,None]
        if mode in ('flat_joint','flat_outcome','full_outcome'):
            kernels=scope*freshness
            den=kernels@identity+alpha
            atoms=kernels[:,:,None,:]*match/den[...,None]
            unknown=alpha/den
        else:
            local=torch.exp(-distances[0])[None]
            direct=local*freshness
            remainder=(1-local)*scope*freshness
            # Complete-condition candidates remain the original zero-prior models.
            remainder=remainder*(self.expert_scope!=0)[:,None,None]
            direct_mass=direct@identity
            remainder_mass=remainder@identity
            prior_mass=alpha/(direct_mass+alpha)
            atoms=direct[:,:,None,:]*match/(direct_mass+alpha)[...,None]
            atoms=atoms+prior_mass[...,None]*remainder[:,:,None,:]*match/(remainder_mass+alpha)[...,None]
            unknown=prior_mass*alpha/(remainder_mass+alpha)
        return torch.cat((unknown[...,None],atoms),-1)

    def read_joint(self,distances,identity,memory,mode):
        distribution=self.candidate_distributions(distances,identity,memory,mode)
        means=distribution@memory.atoms
        profiles=self.profile(means.permute(1,2,0,3))
        weights=self.credit_weights(profiles,identity,memory,'profile_transfer')
        errors=memory.errors if mode in ('flat_joint','joint_prior_joint') else memory.outcome_errors
        loss=weights@(errors-errors[:,self.reference_index:self.reference_index+1])
        counts=self.multiplicities(distances,identity,mode)
        logits=self.selection(loss)-counts[self.expert_scope].permute(1,2,0).log()
        if mode=='full_outcome':
            logits=logits.masked_fill((self.expert_scope!=0)[None,None],-torch.inf)
        allocation=logits.softmax(-1)
        pooled=torch.einsum('qak,kqan->qan',allocation,distribution[...,1:])
        return pooled,allocation,loss,counts,distribution,profiles

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='joint_prior_outcome'):
        c=self.config
        if not len(memory):
            result=super().forward(observation,goal,memory)
            result['mode']=mode
            if mode=='full_outcome':
                logits=torch.zeros_like(result['allocation']).masked_fill((self.expert_scope!=0)[None],-torch.inf)
                result['allocation']=logits.softmax(-1)
            return result
        x=torch.as_tensor(observation,dtype=torch.float32).reshape(1,-1)
        g=torch.as_tensor(goal,dtype=torch.float32)
        identity=memory.action@self.action_match.weight[0]@self.action_basis.T
        distances=torch.cat((self.distances(x,memory.source),memory.successor_distances),1)
        pooled,allocation,loss,counts,distributions,profiles=self.read_joint(distances,identity,memory,mode)
        reward=self.goal_readout(memory.feedback,g.expand_as(memory.feedback)).flatten()
        values=reward
        for _ in range(c.depth-1):
            if len(memory.live_indices):
                next_q=pooled[1:]@values
                update=self.backup(torch.stack((reward[memory.live_indices],next_q.max(-1).values),-1)).flatten()
                values=reward.clone(); values[memory.live_indices]=update
        q=pooled[0]@values
        probabilities=(1-c.exploration)*self.policy_scale(q[:,None]).flatten().softmax(-1)+c.exploration/c.actions
        distribution=distributions[:,0]
        return dict(q=q,probabilities=probabilities,outcome_mean=pooled[0]@memory.feedback,
                    allocation=allocation[0],loss_state=loss[0],scope_multiplicity=counts[:,0],
                    expert_distribution=distribution,joint_prediction=distribution@memory.atoms,
                    profile=profiles[0],unknown_mass=(allocation[0]*distribution[:,:,0].T).sum(-1),
                    mode=mode,memory_size=len(memory))


class JointMemory(previous.previous.ConditionalMemory):
    def __init__(self,net):
        super().__init__(net)
        self.profiles=torch.empty(0,net.experts*self.atoms.shape[1])
        self.outcome_errors=torch.empty(0,net.experts)
        self.last_outcome_score=None

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        f=self.net.config.outcomes
        cols=list(range(f))+[self.atoms.shape[1]-1]
        atoms=self.atoms[:,cols]
        raw=torch.tensor(list(feedback)+list(next_observation)+[float(terminal)],dtype=torch.float32)
        target=self.net.joint_encoder(raw)[cols]
        pair=torch.linalg.vector_norm(atoms[:,None]-atoms[None,:],dim=-1)
        score=self.net.energy(prediction['expert_distribution'][:,action],atoms,pair,target)
        inserted=super().observe(event_id,source,action,feedback,next_observation,terminal,prediction)
        if inserted:
            self.outcome_errors=torch.cat((self.outcome_errors,score[0][None]))
            self.profiles=torch.cat((self.profiles,prediction['profile'][action][None]))
            self.last_outcome_score=dict(error=score[0].tolist(),distance_to_actual=score[1].tolist(),
                pair_distance=score[2].tolist(),forecast_memory_size=prediction['memory_size'])
        return inserted


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=JointContextProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']); return net
