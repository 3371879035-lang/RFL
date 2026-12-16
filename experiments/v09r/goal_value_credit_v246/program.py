"""Frozen, goal-projected validation credit for historical applicability."""
import importlib.util
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v244_value_parent',HERE.parent/'trajectory_credit_v244/program.py')
previous=importlib.util.module_from_spec(spec);sys.modules[spec.name]=previous;spec.loader.exec_module(previous)
Config=previous.Config;weight_hash=previous.weight_hash;save_model=previous.save_model


class ValueProgram(previous.TrajectoryProgram):
    def read_value(self,distances,identity,memory,goal):
        distribution=self.candidate_distributions(distances,identity,memory,'episode_path')
        profiles=self.profile((distribution@memory.atoms).permute(1,2,0,3))
        weights=self.credit_weights(profiles,identity,memory,'profile_transfer')
        same_goal=(memory.value_goals==goal).all(-1)
        if same_goal.any():
            w=weights[...,same_goal];w=w/w.sum(-1,keepdim=True)
            errors=memory.value_errors[same_goal]
            losses=w@(errors-errors[:,self.reference_index:self.reference_index+1])
        else:
            losses=torch.zeros(*profiles.shape[:-1],self.experts)
        times=len(self.time_constants)
        if len(memory.credit_indices):
            credits=memory.credit_path
            relative=credits[:,:times]-credits[:,self.reference_index:self.reference_index+1]
            time_losses=self.trajectory_weights(profiles,memory)@relative
        else:time_losses=torch.zeros(*losses.shape[:-1],times)
        counts=self.multiplicities(distances,identity,'episode_path')
        allocation=self.factor_allocation(losses,counts,time_losses)
        pooled=torch.einsum('qak,kqan->qan',allocation,distribution[...,1:])
        return pooled,allocation,losses,counts,distribution,profiles

    @torch.inference_mode()
    def forward(self,observation,goal,memory,mode='goal_bellman'):
        c=self.config;g=torch.as_tensor(goal,dtype=torch.float32)
        if not len(memory):
            result=super().forward(observation,goal,memory,'episode_path')
            result.update(mode=mode,value_mean=torch.zeros(self.experts,c.actions),critic_values=torch.empty(0),value_goal=g.clone(),value_mode=mode)
            return result
        x=torch.as_tensor(observation,dtype=torch.float32).reshape(1,-1)
        identity=memory.action@self.action_match.weight[0]@self.action_basis.T
        distances=torch.cat((self.distances(x,memory.source),memory.successor_distances),1)
        pooled,allocation,losses,counts,distribution,profiles=self.read_value(distances,identity,memory,g)
        reward=self.goal_readout(memory.feedback,g.expand_as(memory.feedback)).flatten()
        values=reward;critic_values=torch.zeros_like(reward)
        for _ in range(c.depth-1):
            critic_values=values
            values=reward.clone()
            if len(memory.live_indices):
                next_q=pooled[1:]@critic_values
                values[memory.live_indices]=self.backup(torch.stack((reward[memory.live_indices],next_q.max(-1).values),-1)).flatten()
        q=pooled[0]@values
        probabilities=(1-c.exploration)*self.policy_scale(q[:,None]).flatten().softmax(-1)+c.exploration/c.actions
        dist=distribution[:,0]
        value_mean=dist[...,1:]@(reward if mode=='goal_now' else values)
        return dict(q=q,probabilities=probabilities,outcome_mean=pooled[0]@memory.feedback,
            allocation=allocation[0],loss_state=losses[0],scope_multiplicity=counts[:,0],
            expert_distribution=dist,joint_prediction=dist@memory.atoms,profile=profiles[0],
            unknown_mass=(allocation[0]*dist[:,:,0].T).sum(-1),mode=mode,memory_size=len(memory),
            temporal_allocation=allocation[0].reshape(c.actions,len(self.masks),len(self.time_constants)).sum(-2),
            completed_episodes_before=len(memory.episode_credits),credit_rows_before=len(memory.credit_indices),
            value_mean=value_mean,critic_values=critic_values.clone(),value_goal=g.clone(),value_mode=mode)


class ValueMemory(previous.TrajectoryMemory):
    def __init__(self,net):
        super().__init__(net)
        self.value_errors=torch.empty(0,net.experts)
        self.value_goals=torch.empty(0,net.config.outcomes)
        self.last_value_score=None

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        goal=prediction['value_goal'];mode=prediction['value_mode'];before=len(self)
        immediate=float(torch.dot(torch.as_tensor(feedback,dtype=torch.float32),goal));continuation=0.
        if mode=='goal_bellman' and not terminal and before:
            x=torch.as_tensor(next_observation,dtype=torch.float32)[None]
            identity=self.action@self.net.action_match.weight[0]@self.net.action_basis.T
            pooled=self.net.read_value(self.net.distances(x,self.source),identity,self,goal)[0]
            continuation=float((pooled[0]@prediction['critic_values']).max())
        target=immediate+self.net.config.discount*continuation
        mean=prediction['value_mean'][:,action]
        error=(mean-target).square()
        inserted=super().observe(event_id,source,action,feedback,next_observation,terminal,prediction)
        if inserted:
            self.value_errors=torch.cat((self.value_errors,error[None]))
            self.value_goals=torch.cat((self.value_goals,goal[None]))
            self.last_value_score=dict(error=error.tolist(),forecast=mean.tolist(),target=target,
                immediate=immediate,continuation=continuation,goal=goal.tolist(),mode=mode,
                forecast_memory_size=prediction['memory_size'],target_memory_size=before)
        return inserted


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=ValueProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']);return net
