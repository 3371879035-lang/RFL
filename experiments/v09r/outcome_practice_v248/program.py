"""Frozen neural action values from actual completed trajectories."""
from pathlib import Path
import importlib.util
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v247_outcome_parent',HERE.parent/'practice_policy_v247/program.py')
previous=importlib.util.module_from_spec(spec);sys.modules[spec.name]=previous;spec.loader.exec_module(previous)
weight_hash=previous.weight_hash;execution_policy=previous.execution_policy


class OutcomeValueNet(nn.Module):
    def __init__(self,observation_dim=5,actions=3,outcomes=2,distance_scale=4.,time_constant=32.,discount=.95):
        super().__init__()
        self.config=dict(observation_dim=observation_dim,actions=actions,outcomes=outcomes,
                         distance_scale=distance_scale,time_constant=time_constant,discount=discount)
        d=observation_dim
        self.difference=nn.Linear(2*d,2*d,bias=False)
        self.distance=nn.Linear(2*d,1,bias=False)
        self.age=nn.Linear(1,1,bias=False)
        self.action_match=nn.Bilinear(actions,actions,1,bias=False)
        self.goal_readout=nn.Bilinear(outcomes,outcomes,1,bias=False)
        self.return_backup=nn.Linear(2,1,bias=False)
        self.register_buffer('action_basis',torch.eye(actions))
        with torch.no_grad():
            for p in self.parameters():p.zero_()
            eye=torch.eye(d)
            self.difference.weight[:d,:d]=eye;self.difference.weight[:d,d:]=-eye
            self.difference.weight[d:,:d]=-eye;self.difference.weight[d:,d:]=eye
            self.distance.weight.fill_(distance_scale);self.age.weight.fill_(1/time_constant)
            self.action_match.weight[0].copy_(torch.eye(actions))
            self.goal_readout.weight[0].copy_(torch.eye(outcomes))
            self.return_backup.weight[0]=torch.tensor([1.,discount])
        self.requires_grad_(False);self.eval()

    @torch.inference_mode()
    def forward(self,observation,goal,memory):
        a=self.config['actions']
        if not memory.episodes:
            return dict(alpha=torch.ones(a),beta=torch.ones(a),mean=torch.full((a,),.5),
                        evidence_mass=torch.zeros(a),rows=0,episodes=0)
        x=torch.as_tensor(observation,dtype=torch.float32)[None].expand(len(memory.source),-1)
        delta=F.relu(self.difference(torch.cat((x,memory.source),-1)))
        kernel=torch.exp(-self.distance(delta).flatten())
        identity=memory.actions@self.action_match.weight[0]@self.action_basis.T
        support=kernel[:,None]*identity
        per_episode=torch.zeros(len(memory.episodes),a)
        per_episode.index_add_(0,memory.episode_index,support)
        normalized=support/per_episode.clamp_min(1)[memory.episode_index]
        ages=(len(memory.episodes)-1-memory.episode_index).float()[:,None]
        weights=normalized*torch.exp(-self.age(ages))
        g=torch.as_tensor(goal,dtype=torch.float32)[None].expand_as(memory.returns)
        outcome=self.goal_readout(memory.returns,g).flatten()
        alpha=1+weights.T@outcome;beta=1+weights.T@(1-outcome)
        return dict(alpha=alpha,beta=beta,mean=alpha/(alpha+beta),evidence_mass=weights.sum(0),
                    rows=len(memory.source),episodes=len(memory.episodes))


class OutcomeMemory:
    def __init__(self,net):
        self.net=net;self.episodes=[];self.pending=[]
        c=net.config
        self.source=torch.empty(0,c['observation_dim']);self.actions=torch.empty(0,c['actions'])
        self.returns=torch.empty(0,c['outcomes']);self.episode_index=torch.empty(0,dtype=torch.long)

    @torch.inference_mode()
    def observe(self,event):
        self.pending.append(event)
        if not event['terminal']:return None
        continuation=torch.zeros(self.net.config['outcomes']);returns=[]
        for row in reversed(self.pending):
            facts=torch.tensor(row['feedback'],dtype=torch.float32)
            continuation=self.net.return_backup(torch.stack((facts,continuation),-1)).flatten()
            returns.append(continuation)
        returns=torch.stack(list(reversed(returns)));e=len(self.episodes);n=len(self.pending)
        record=dict(episode=e,event_ids=[r['id'] for r in self.pending],sources=[r['source'] for r in self.pending],
                    actions=[r['action'] for r in self.pending],returns=returns.tolist())
        self.source=torch.cat((self.source,torch.tensor(record['sources'],dtype=torch.float32)))
        self.actions=torch.cat((self.actions,self.net.action_basis[record['actions']]))
        self.returns=torch.cat((self.returns,returns))
        self.episode_index=torch.cat((self.episode_index,torch.full((n,),e,dtype=torch.long)))
        self.episodes.append(record);self.pending=[];return record


class ThreeWayRouter(previous.PracticeRouter):
    def __init__(self):
        super().__init__()
        self.head_match=nn.Bilinear(3,3,1,bias=False)
        self.head_basis=torch.eye(3)
        with torch.no_grad():self.head_match.weight[0].copy_(torch.eye(3))
        self.requires_grad_(False);self.eval()

    @torch.inference_mode()
    def forward(self,profile,memory):
        if not memory.rows:
            return dict(alpha=torch.ones(3),beta=torch.ones(3),evidence=torch.empty(0))
        return super().forward(profile,memory)


class ThreeWayMemory(previous.TrialMemory):
    def __init__(self,router):
        super().__init__(router);self.heads=torch.empty(0,3)


def save_net(net,path):
    with Path(path).open('xb') as f:torch.save(dict(config=net.config,state_dict=net.state_dict()),f)


def load_net(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=OutcomeValueNet(**d['config']);net.load_state_dict(d['state_dict']);return net
