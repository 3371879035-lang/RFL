"""Explicitly written neural operators; actual experience lives in event memory.

No environment import, optimizer, task-specific action rule, or pretrained tensor.
The empirical transition graph is cached only because weights are fixed here.
"""
from dataclasses import asdict, dataclass
import hashlib

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    observation_dim: int = 5
    actions: int = 3
    outcomes: int = 2
    distance_scale: float = 4.0
    memory_time_constant: float = 32.0
    prior_mass: float = 0.1
    discount: float = 0.95
    depth: int = 4
    temperature: float = 0.15
    exploration: float = 0.15


class WrittenFeedbackNet(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        d, a, f = config.observation_dim, config.actions, config.outcomes
        self.difference = nn.Linear(2*d, 2*d, bias=False)
        self.distance = nn.Linear(2*d, 1, bias=False)
        self.age = nn.Linear(1, 1, bias=False)
        self.action_match = nn.Bilinear(a, a, 1, bias=False)
        self.outcome = nn.Linear(f, f, bias=False)
        self.goal_readout = nn.Bilinear(f, f, 1, bias=False)
        self.backup = nn.Linear(2, 1, bias=False)
        self.policy_scale = nn.Linear(1, 1, bias=False)
        self.register_buffer('action_basis', torch.eye(a))
        self.write_weights()

    @torch.no_grad()
    def write_weights(self):
        """Every parameter is assigned, including every zero; no random remainder."""
        for parameter in self.parameters():
            parameter.zero_()
        d, f = self.config.observation_dim, self.config.outcomes
        eye = torch.eye(d)
        self.difference.weight[:d, :d] = eye
        self.difference.weight[:d, d:] = -eye
        self.difference.weight[d:, :d] = -eye
        self.difference.weight[d:, d:] = eye
        self.distance.weight.fill_(self.config.distance_scale)
        self.age.weight.fill_(1/self.config.memory_time_constant)
        self.action_match.weight[0].copy_(torch.eye(self.config.actions))
        self.outcome.weight.copy_(torch.eye(f))
        self.goal_readout.weight[0].copy_(torch.eye(f))
        self.backup.weight[0] = torch.tensor([1., self.config.discount])
        self.policy_scale.weight.fill_(1/self.config.temperature)
        self.requires_grad_(False)
        self.eval()

    def kernel(self, query, source):
        q = query[:, None, :].expand(-1, len(source), -1)
        s = source[None, :, :].expand(len(query), -1, -1)
        differences = F.relu(self.difference(torch.cat((q, s), -1)))
        return torch.exp(-self.distance(differences).squeeze(-1))

    def _read(self, kernel, identity, values):
        mass = kernel @ identity
        estimate = (kernel @ (identity*values[:, None]))/(mass+self.config.prior_mass)
        return estimate, mass

    @torch.inference_mode()
    def forward(self, observation, goal, memory, *, depth=None, read_history=True):
        x = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        g = torch.as_tensor(goal, dtype=torch.float32)
        a, f = self.config.actions, self.config.outcomes
        if len(memory) == 0 or not read_history:
            q = torch.zeros(a)
            return dict(q=q, probabilities=torch.full((a,), 1/a), support=q.clone(),
                        unknown_mass=torch.ones(a), outcome_mean=torch.zeros(a, f),
                        outcome_disagreement=torch.zeros(a, f), references=[[] for _ in range(a)])
        depth = self.config.depth if depth is None else depth
        age = torch.arange(len(memory)-1, -1, -1, dtype=torch.float32)[:, None]
        freshness = torch.exp(-self.age(age).flatten())
        # Rows are memory events, columns are candidate action identities.
        identity = memory.action @ self.action_match.weight[0] @ self.action_basis.T
        observed = self.outcome(memory.feedback)
        reward = self.goal_readout(observed, g.expand_as(observed)).flatten()
        values = reward
        successor_kernel = memory.successor_kernel*freshness[None, :]
        for _ in range(depth-1):
            next_q, _ = self._read(successor_kernel, identity, values)
            continuation = (1-memory.terminal)*next_q.max(-1).values
            values = self.backup(torch.stack((reward, continuation), -1)).flatten()
        query_kernel = self.kernel(x, memory.source)*freshness[None, :]
        q, mass = self._read(query_kernel, identity, values)
        q, mass = q[0], mass[0]
        logits = self.policy_scale(q[:, None]).flatten()
        probabilities = ((1-self.config.exploration)*logits.softmax(-1)
                         + self.config.exploration/a)
        weights = query_kernel[0, :, None]*identity/(mass+self.config.prior_mass)[None, :]
        mean = weights.T @ observed
        second = weights.T @ observed.square()
        # Includes explicit zero-valued unknown prior; not a confidence interval.
        disagreement = second-mean.square()
        refs = []
        for action in range(a):
            ranked = weights[:, action].topk(min(3, len(memory)))
            refs.append([(memory.rows[int(i)]['id'], float(w)) for i, w in zip(ranked.indices, ranked.values) if w > 0])
        return dict(q=q, probabilities=probabilities, support=mass,
                    unknown_mass=self.config.prior_mass/(mass+self.config.prior_mass),
                    outcome_mean=mean, outcome_disagreement=disagreement, references=refs)


class EventMemory:
    def __init__(self, net):
        self.net = net
        c = net.config
        self.rows = []
        self.ids = {}
        self.source = torch.empty(0, c.observation_dim)
        self.next = torch.empty(0, c.observation_dim)
        self.action = torch.empty(0, c.actions)
        self.feedback = torch.empty(0, c.outcomes)
        self.terminal = torch.empty(0)
        self.successor_kernel = torch.empty(0, 0)

    def __len__(self):
        return len(self.rows)

    @torch.inference_mode()
    def observe(self, event_id, source, action, feedback, next_observation, terminal):
        row = dict(id=str(event_id), source=list(map(float, source)), action=int(action),
                   feedback=list(map(float, feedback)), next=list(map(float, next_observation)), terminal=bool(terminal))
        if row['id'] in self.ids:
            if self.rows[self.ids[row['id']]] != row:
                raise ValueError('One event ID cannot denote two different actual events')
            return False
        x = torch.tensor(row['source'])[None]
        nxt = torch.tensor(row['next'])[None]
        sources = torch.cat((self.source, x))
        column = self.net.kernel(self.next, x)
        upper = torch.cat((self.successor_kernel, column), -1)
        bottom = self.net.kernel(nxt, sources)
        self.successor_kernel = torch.cat((upper, bottom), 0)
        self.source = sources
        self.next = torch.cat((self.next, nxt))
        self.action = torch.cat((self.action, self.net.action_basis[action][None]))
        self.feedback = torch.cat((self.feedback, torch.tensor(row['feedback'])[None]))
        self.terminal = torch.cat((self.terminal, torch.tensor([float(terminal)])))
        self.ids[row['id']] = len(self.rows)
        self.rows.append(row)
        return True

    @classmethod
    def from_rows(cls, net, rows):
        memory = cls(net)
        for row in rows:
            memory.observe(row['id'], row['source'], row['action'], row['feedback'], row['next'], row['terminal'])
        return memory


def weight_hash(net):
    h = hashlib.sha256()
    for name, tensor in net.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_model(net, path):
    with open(path, 'xb') as output:
        torch.save(dict(config=asdict(net.config), state_dict=net.state_dict(),
                        origin='explicit_weight_program_no_parameter_training'), output)


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    net = WrittenFeedbackNet(Config(**state['config']))
    net.load_state_dict(state['state_dict'])
    return net
