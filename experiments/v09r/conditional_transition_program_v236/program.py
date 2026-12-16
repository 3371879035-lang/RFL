"""Written frozen operators; conditional transition reliability from real memory."""
from dataclasses import asdict
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

OLD = Path(__file__).resolve().parent.parent/'adaptive_weight_program_v235'
spec = importlib.util.spec_from_file_location('v235_reference_program', OLD/'adaptive.py')
previous = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = previous
spec.loader.exec_module(previous)
baseline, Config = previous.baseline, previous.Config


class ConditionalProgram(nn.Module):
    def __init__(self, config=Config(), time_constants=(4.,32.,128.), error_time_constant=12., eta=24.):
        super().__init__()
        self.config, self.time_constants = config, tuple(time_constants)
        self.error_time_constant, self.eta = error_time_constant, eta
        d, a, f = config.observation_dim, config.actions, config.outcomes
        masks = torch.cat((torch.ones(1,d), torch.zeros(1,d), torch.eye(d)))
        self.experts = len(masks)*len(time_constants)
        self.register_buffer('masks', masks)
        self.register_buffer('expert_scope', torch.arange(len(masks)).repeat_interleave(len(time_constants)))
        self.register_buffer('expert_age', torch.arange(len(time_constants)).repeat(len(masks)))
        self.register_buffer('action_basis', torch.eye(a))
        self.difference = nn.Linear(2*d, 2*d, bias=False)
        self.scope_distance = nn.Linear(2*d, len(masks), bias=False)
        self.age = nn.Linear(1,self.experts,bias=False)
        self.reliability_age = nn.Linear(1,1,bias=False)
        self.action_match = nn.Bilinear(a,a,1,bias=False)
        self.joint_encoder = nn.Linear(f+d+1,f+d+1,bias=False)
        self.goal_readout = nn.Bilinear(f,f,1,bias=False)
        self.selection = nn.Linear(self.experts,self.experts,bias=False)
        self.backup = nn.Linear(2,1,bias=False)
        self.policy_scale = nn.Linear(1,1,bias=False)
        self.write_weights()

    @torch.no_grad()
    def write_weights(self):
        for p in self.parameters():
            p.zero_()
        d, f = self.config.observation_dim, self.config.outcomes
        eye = torch.eye(d)
        self.difference.weight[:d,:d] = eye
        self.difference.weight[:d,d:] = -eye
        self.difference.weight[d:,:d] = -eye
        self.difference.weight[d:,d:] = eye
        self.scope_distance.weight.copy_(self.config.distance_scale*torch.cat((self.masks,self.masks),1))
        self.age.weight[:,0] = 1/torch.tensor(self.time_constants)[self.expert_age]
        self.reliability_age.weight.fill_(1/self.error_time_constant)
        self.action_match.weight[0].copy_(torch.eye(self.config.actions))
        scales = torch.tensor([1/math.sqrt(f)]*f+[1/math.sqrt(d)]*d+[1.])
        self.joint_encoder.weight.copy_(torch.diag(scales))
        self.goal_readout.weight[0].copy_(torch.eye(f))
        self.selection.weight.copy_(-self.eta*torch.eye(self.experts))
        self.backup.weight[0] = torch.tensor([1.,self.config.discount])
        self.policy_scale.weight.fill_(1/self.config.temperature)
        self.requires_grad_(False)
        self.eval()

    def distances(self, queries, sources):
        q = queries[:,None,:].expand(-1,len(sources),-1)
        s = sources[None,:,:].expand(len(queries),-1,-1)
        delta = F.relu(self.difference(torch.cat((q,s),-1)))
        return self.scope_distance(delta).permute(2,0,1)

    @staticmethod
    def equivalent_scope_counts(distances, identity):
        equal = distances[:,None] == distances[None,:]
        conflicts = (~equal).float() @ identity
        return (conflicts == 0).sum(0).float()  # scope, query, action

    def read(self, distances, identity, memory, mode):
        c = self.config
        ages = torch.arange(len(memory)-1,-1,-1,dtype=torch.float32)[:,None]
        if mode == 'joint_global':
            h = torch.exp(-self.reliability_age(ages).flatten())[None,None,:]
            losses = (h @ memory.errors)/(h.sum(-1,keepdim=True)+c.prior_mass)
            losses = losses.expand(distances.shape[1],c.actions,-1)
        else:
            h = torch.exp(-distances[0]-self.reliability_age(ages).flatten()[None])
            h = h[:,None,:]*identity.T[None]
            losses = (h @ memory.errors)/(h.sum(-1,keepdim=True)+c.prior_mass)
        counts = self.equivalent_scope_counts(distances,identity)
        log_prior_divisor = counts[self.expert_scope].permute(1,2,0).log()
        allocation = (self.selection(losses)-log_prior_divisor).softmax(-1)
        kernels = torch.exp(-distances)[self.expert_scope]*torch.exp(-self.age(ages).T)[:,None,:]
        denom = kernels @ identity+c.prior_mass
        coefficient = allocation.permute(2,0,1)/denom
        pooled = torch.einsum('kqn,kqa->qan',kernels,coefficient)*identity.T[None]
        return pooled, allocation, losses, counts, kernels, denom

    @torch.inference_mode()
    def forward(self, observation, goal, memory, mode='joint_local'):
        c = self.config
        x = torch.as_tensor(observation,dtype=torch.float32).reshape(1,-1)
        g = torch.as_tensor(goal,dtype=torch.float32)
        if not len(memory):
            return dict(q=torch.zeros(c.actions), probabilities=torch.full((c.actions,),1/c.actions),
                        outcome_mean=torch.zeros(c.actions,c.outcomes),
                        allocation=torch.full((c.actions,self.experts),1/self.experts),
                        loss_state=torch.zeros(c.actions,self.experts),
                        scope_multiplicity=torch.full((len(self.masks),c.actions),float(len(self.masks))),
                        expert_distribution=torch.ones(self.experts,c.actions,1),
                        joint_prediction=torch.zeros(self.experts,c.actions,c.outcomes+c.observation_dim+1),
                        unknown_mass=torch.ones(c.actions), references=[[] for _ in range(c.actions)],
                        mode=mode, memory_size=0)
        identity = memory.action @ self.action_match.weight[0] @ self.action_basis.T
        distances = torch.cat((self.distances(x,memory.source),memory.successor_distances),1)
        pooled, allocation, losses, counts, kernels, denom = self.read(distances,identity,memory,mode)
        reward = self.goal_readout(memory.feedback,g.expand_as(memory.feedback)).flatten()
        values = reward
        for _ in range(c.depth-1):
            if len(memory.live_indices):
                next_q = pooled[1:] @ values
                update = self.backup(torch.stack((reward[memory.live_indices],next_q.max(-1).values),-1)).flatten()
                values = reward.clone()
                values[memory.live_indices] = update
        q = pooled[0] @ values
        probabilities = (1-c.exploration)*self.policy_scale(q[:,None]).flatten().softmax(-1)+c.exploration/c.actions
        atom = kernels[:,0,None,:]*identity.T[None]/denom[:,0,:,None]
        unknown = c.prior_mass/denom[:,0,:]
        distribution = torch.cat((unknown[:,:,None],atom),-1)
        refs = []
        for a in range(c.actions):
            ranked = pooled[0,a].topk(min(3,len(memory)))
            refs.append([(memory.rows[int(i)]['id'],float(w)) for i,w in zip(ranked.indices,ranked.values) if w > 0])
        return dict(q=q, probabilities=probabilities, outcome_mean=pooled[0] @ memory.feedback,
                    allocation=allocation[0], loss_state=losses[0], scope_multiplicity=counts[:,0],
                    expert_distribution=distribution, joint_prediction=distribution @ memory.atoms,
                    unknown_mass=(allocation[0]*unknown.T).sum(-1), references=refs,
                    mode=mode, memory_size=len(memory))

    @staticmethod
    def energy(distribution, atoms, pair_distances, observed):
        # Explicit vector norms avoid cdist's matrix-expansion cancellation at 0.
        first = distribution @ torch.linalg.vector_norm(atoms-observed,dim=-1)
        second = ((distribution @ pair_distances)*distribution).sum(-1)
        return first-.5*second, first, second


class ConditionalMemory:
    def __init__(self, net):
        self.net = net
        c = net.config
        self.rows, self.ids = [], {}
        self.source = torch.empty(0,c.observation_dim)
        self.action = torch.empty(0,c.actions)
        self.feedback = torch.empty(0,c.outcomes)
        self.live_next = torch.empty(0,c.observation_dim)
        self.live_indices = torch.empty(0,dtype=torch.long)
        self.successor_distances = torch.empty(len(net.masks),0,0)
        self.atoms = torch.zeros(1,c.outcomes+c.observation_dim+1)
        self.joint_distances = torch.zeros(1,1)
        self.immediate_distances = torch.zeros(1,1)
        self.errors = torch.empty(0,net.experts)
        self.last_score = None

    def __len__(self):
        return len(self.rows)

    @torch.inference_mode()
    def observe(self,event_id,source,action,feedback,next_observation,terminal,prediction):
        row = dict(id=str(event_id),source=list(map(float,source)),action=int(action),
                   feedback=list(map(float,feedback)),next=list(map(float,next_observation)),terminal=bool(terminal))
        if row['id'] in self.ids:
            if self.rows[self.ids[row['id']]] != row:
                raise ValueError('One event ID cannot denote two actual events')
            return False
        atom = self.net.joint_encoder(torch.tensor(row['feedback']+row['next']+[float(terminal)]))
        distribution = prediction['expert_distribution'][:,action]
        if prediction['mode'] == 'immediate_local':
            f = self.net.config.outcomes
            error, first, second = self.net.energy(distribution,self.atoms[:,:f],self.immediate_distances,atom[:f])
        else:
            error, first, second = self.net.energy(distribution,self.atoms,self.joint_distances,atom)
        self.last_score = dict(error=error.tolist(),distance_to_actual=first.tolist(),pair_distance=second.tolist(),
                               forecast_memory_size=prediction['memory_size'])
        self.errors = torch.cat((self.errors,error[None]))
        x, nxt = torch.tensor(row['source'])[None],torch.tensor(row['next'])[None]
        sources = torch.cat((self.source,x))
        column = self.net.distances(self.live_next,x)
        self.successor_distances = torch.cat((self.successor_distances,column),-1)
        if not terminal:
            new_row = self.net.distances(nxt,sources)
            self.successor_distances = torch.cat((self.successor_distances,new_row),1)
            self.live_next = torch.cat((self.live_next,nxt))
            self.live_indices = torch.cat((self.live_indices,torch.tensor([len(self.rows)])))
        for name,width in (('joint_distances',len(atom)),('immediate_distances',self.net.config.outcomes)):
            old = getattr(self,name)
            col = torch.linalg.vector_norm(self.atoms[:,:width]-atom[:width],dim=-1)
            setattr(self,name,torch.cat((torch.cat((old,col[:,None]),1),torch.cat((col,torch.zeros(1)))[None]),0))
        self.atoms = torch.cat((self.atoms,atom[None]))
        self.source = sources
        self.action = torch.cat((self.action,self.net.action_basis[action][None]))
        self.feedback = torch.cat((self.feedback,torch.tensor(row['feedback'])[None]))
        self.ids[row['id']] = len(self.rows)
        self.rows.append(row)
        return True


def weight_hash(net):
    h = hashlib.sha256()
    for name,value in net.state_dict().items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_model(net,path):
    with open(path,'xb') as f:
        torch.save(dict(config=asdict(net.config),time_constants=net.time_constants,
                        error_time_constant=net.error_time_constant,eta=net.eta,state_dict=net.state_dict()),f)


def load_model(path):
    d = torch.load(path,map_location='cpu',weights_only=True)
    net = ConditionalProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'])
    net.load_state_dict(d['state_dict'])
    return net
