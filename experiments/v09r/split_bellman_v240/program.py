"""Separate evidence for immediate and continuation terms, with frozen weights."""
from pathlib import Path
import importlib.util
import sys
import torch

ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location('v238_split_parent',ROOT/'transfer_credit_program_v238'/'program.py')
previous=importlib.util.module_from_spec(spec); sys.modules[spec.name]=previous; spec.loader.exec_module(previous)
spec2=importlib.util.spec_from_file_location('v239_comparison_parent',ROOT/'consequence_score_v239'/'program.py')
projection=importlib.util.module_from_spec(spec2); sys.modules[spec2.name]=projection; spec2.loader.exec_module(projection)
Config=previous.Config; weight_hash=previous.weight_hash
save_model=previous.save_model


class SplitProgram(previous.TransferProgram):
    def read_split(self,distances,identity,memory,mode):
        # The same recorded fact and same conditional validation weight can be
        # useful for one prediction responsibility but not another.
        ages=torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)[:,None]
        kernels=torch.exp(-distances)[self.expert_scope]*torch.exp(-self.age(ages).T)[:,None,:]
        den=kernels@identity+self.config.prior_mass
        means=torch.einsum('kqn,na,nd->kqad',kernels,identity,memory.atoms[1:])/den[...,None]
        weights=self.credit_weights(self.profile(means.permute(1,2,0,3)),identity,memory,'profile_transfer')
        counts=self.equivalent_scope_counts(distances,identity)
        divisor=counts[self.expert_scope].permute(1,2,0).log()
        immediate=memory.errors if mode=='shared_joint' else memory.outcome_errors
        continuation=memory.continuation_errors if mode=='split_live' else memory.errors
        pools=[]; allocations=[]; losses=[]
        for errors in (immediate,continuation):
            loss=weights@(errors-errors[:,self.reference_index:self.reference_index+1])
            allocation=(self.selection(loss)-divisor).softmax(-1)
            pool=torch.einsum('kqn,kqa->qan',kernels,allocation.permute(2,0,1)/den)*identity.T[None]
            pools.append(pool); allocations.append(allocation); losses.append(loss)
        return pools,allocations,losses,counts,kernels,den

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='split_live'):
        c=self.config
        if not len(memory):
            p=super().forward(observation,goal,memory)
            p['mode']=mode; p['allocation_continuation']=p['allocation']; p['loss_continuation']=p['loss_state']
            return p
        x=torch.as_tensor(observation,dtype=torch.float32).reshape(1,-1)
        g=torch.as_tensor(goal,dtype=torch.float32)
        identity=memory.action@self.action_match.weight[0]@self.action_basis.T
        distances=torch.cat((self.distances(x,memory.source),memory.successor_distances),1)
        pools,alloc,loss,counts,kernels,den=self.read_split(distances,identity,memory,mode)
        reward=self.goal_readout(memory.feedback,g.expand_as(memory.feedback)).flatten()
        immediate=pools[0]@reward
        q=immediate
        for _ in range(c.depth-1):
            future=torch.zeros(len(memory))
            future[memory.live_indices]=q[1:].max(-1).values
            q=immediate+c.discount*(pools[1]@future)
        policy=(1-c.exploration)*self.policy_scale(q[0,:,None]).flatten().softmax(-1)+c.exploration/c.actions
        atom=kernels[:,0,None,:]*identity.T[None]/den[:,0,:,None]
        unknown=c.prior_mass/den[:,0,:]
        distribution=torch.cat((unknown[:,:,None],atom),-1)
        joint=distribution@memory.atoms
        return dict(q=q[0],probabilities=policy,outcome_mean=pools[0][0]@memory.feedback,
                    allocation=alloc[0][0],allocation_continuation=alloc[1][0],
                    loss_state=loss[0][0],loss_continuation=loss[1][0],scope_multiplicity=counts[:,0],
                    expert_distribution=distribution,joint_prediction=joint,
                    profile=self.profile(joint.permute(1,0,2)),unknown_mass=(alloc[0][0]*unknown.T).sum(-1),
                    mode=mode,memory_size=len(memory))


class SplitMemory(previous.previous.ConditionalMemory):
    def __init__(self,net):
        super().__init__(net)
        self.profiles=torch.empty(0,net.experts*self.atoms.shape[1])
        self.outcome_errors=torch.empty(0,net.experts)
        self.continuation_errors=torch.empty(0,net.experts)
        self.last_scores=None

    @staticmethod
    def projections(atoms,f):
        outcome=torch.cat((atoms[:,:f],atoms[:,-1:]),1)
        live=torch.cat((atoms[:,f:-1]*(1-atoms[:,-1:]),atoms[:,-1:]),1)
        return outcome,live

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        actual=self.net.joint_encoder(torch.tensor(list(feedback)+list(next_observation)+[float(terminal)],dtype=torch.float32))
        atoms=self.projections(self.atoms,self.net.config.outcomes)
        targets=self.projections(actual[None],self.net.config.outcomes)
        p=prediction['expert_distribution'][:,action]; scores=[]
        for a,y in zip(atoms,targets):
            pair=torch.linalg.vector_norm(a[:,None]-a[None,:],dim=-1)
            scores.append(self.net.energy(p,a,pair,y[0]))
        inserted=super().observe(event_id,source,action,feedback,next_observation,terminal,prediction)
        if inserted:
            self.outcome_errors=torch.cat((self.outcome_errors,scores[0][0][None]))
            self.continuation_errors=torch.cat((self.continuation_errors,scores[1][0][None]))
            self.profiles=torch.cat((self.profiles,prediction['profile'][action][None]))
            self.last_scores={'joint':self.last_score}
            for name,score in zip(('outcome','continuation'),scores):
                self.last_scores[name]=dict(error=score[0].tolist(),distance_to_actual=score[1].tolist(),
                    pair_distance=score[2].tolist(),forecast_memory_size=prediction['memory_size'])
        return inserted


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=SplitProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']); return net
