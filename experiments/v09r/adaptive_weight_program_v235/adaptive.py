"""Fixed neural weights; real events adapt reference-model allocation, not parameters."""
from dataclasses import asdict
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

OLD = Path(__file__).resolve().parent.parent/'weight_program_core_v234'
spec = importlib.util.spec_from_file_location('v234_written_network', OLD/'network.py')
baseline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = baseline
spec.loader.exec_module(baseline)
Config = baseline.Config


class AdaptiveWrittenNet(nn.Module):
    def __init__(self, config=Config(), time_constants=(4., 32., 128.), error_time_constant=12., eta=24.):
        super().__init__()
        self.config = config
        self.time_constants = tuple(time_constants)
        self.error_time_constant = error_time_constant
        self.eta = eta
        d, a, f = config.observation_dim, config.actions, config.outcomes
        scopes = torch.cat((torch.ones(1, d), torch.zeros(1, d), torch.eye(d)))
        self.scope_names = ['all', 'none']+[f'coordinate_{i}' for i in range(d)]
        s, t = len(scopes), len(time_constants)
        self.experts = s*t
        self.register_buffer('scope_masks', scopes)
        self.register_buffer('expert_scope', torch.arange(s).repeat_interleave(t))
        self.register_buffer('expert_age', torch.arange(t).repeat(s))
        self.register_buffer('action_basis', torch.eye(a))
        self.difference = nn.Linear(2*d, 2*d, bias=False)
        self.scope_distance = nn.Linear(2*d, s, bias=False)
        self.age = nn.Linear(1, self.experts, bias=False)
        self.action_match = nn.Bilinear(a, a, 1, bias=False)
        self.outcome = nn.Linear(f, f, bias=False)
        self.goal_readout = nn.Bilinear(f, f, 1, bias=False)
        self.backup = nn.Linear(2, 1, bias=False)
        self.policy_scale = nn.Linear(1, 1, bias=False)
        self.error_reduce = nn.Linear(f, 1, bias=False)
        self.error_filter = nn.Linear(2, 1, bias=False)
        self.selection = nn.Linear(self.experts, self.experts, bias=False)
        self.write_weights()

    @torch.no_grad()
    def write_weights(self):
        for p in self.parameters():
            p.zero_()
        d, f = self.config.observation_dim, self.config.outcomes
        eye = torch.eye(d)
        self.difference.weight[:d, :d] = eye
        self.difference.weight[:d, d:] = -eye
        self.difference.weight[d:, :d] = -eye
        self.difference.weight[d:, d:] = eye
        self.scope_distance.weight.copy_(self.config.distance_scale*torch.cat((self.scope_masks, self.scope_masks), 1))
        rates = torch.tensor(self.time_constants)[self.expert_age]
        self.age.weight[:, 0] = 1/rates
        self.action_match.weight[0].copy_(torch.eye(self.config.actions))
        self.outcome.weight.copy_(torch.eye(f))
        self.goal_readout.weight[0].copy_(torch.eye(f))
        self.backup.weight[0] = torch.tensor([1., self.config.discount])
        self.policy_scale.weight.fill_(1/self.config.temperature)
        self.error_reduce.weight.fill_(1/f)
        rho = math.exp(-1/self.error_time_constant)
        self.error_filter.weight[0] = torch.tensor([rho, 1-rho])
        self.selection.weight.copy_(-self.eta*torch.eye(self.experts))
        self.requires_grad_(False)
        self.eval()

    def kernels(self, query, source):
        q = query[:, None, :].expand(-1, len(source), -1)
        s = source[None, :, :].expand(len(query), -1, -1)
        delta = F.relu(self.difference(torch.cat((q, s), -1)))
        return torch.exp(-self.scope_distance(delta)).permute(2, 0, 1)

    def allocation(self, losses, mode):
        active = torch.ones(self.experts, dtype=torch.bool)
        original_age = self.time_constants.index(self.config.memory_time_constant)
        if mode in ('scope_only', 'single_v234'):
            active &= self.expert_age == original_age
        if mode in ('age_only', 'single_v234'):
            active &= self.expert_scope == 0
        scores = torch.zeros_like(losses) if mode == 'uniform_bank' else self.selection(losses)
        return scores.masked_fill(~active, -torch.inf).softmax(-1)

    def pool(self, kernels, identity, allocation):
        # kernels[K, query, event], identity[event, action]
        denom = kernels @ identity + self.config.prior_mass
        coefficient = allocation[:, None, None]/denom
        pooled = torch.einsum('kqn,kqa->qan', kernels, coefficient)
        pooled = pooled*identity.T[None, :, :]
        unknown = (coefficient*self.config.prior_mass).sum(0)
        return pooled, denom, unknown

    @torch.inference_mode()
    def forward(self, observation, goal, memory, mode='adaptive'):
        c = self.config
        allocation = self.allocation(memory.losses, mode)
        if len(memory) == 0:
            return dict(q=torch.zeros(c.actions), probabilities=torch.full((c.actions,), 1/c.actions),
                        outcome_mean=torch.zeros(c.actions, c.outcomes),
                        expert_mean=torch.zeros(self.experts, c.actions, c.outcomes),
                        allocation=allocation, loss_state=memory.losses.clone(),
                        unknown_mass=torch.ones(c.actions), references=[[] for _ in range(c.actions)])
        x = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
        g = torch.as_tensor(goal, dtype=torch.float32)
        ages = torch.arange(len(memory)-1, -1, -1, dtype=torch.float32)[:, None]
        freshness = torch.exp(-self.age(ages).T)
        identity = memory.action @ self.action_match.weight[0] @ self.action_basis.T
        observed = self.outcome(memory.feedback)
        reward = self.goal_readout(observed, g.expand_as(observed)).flatten()
        values = reward
        if len(memory.live_indices):
            next_kernels = memory.successor_kernels[self.expert_scope]*freshness[:, None, :]
            next_pooled, _, _ = self.pool(next_kernels, identity, allocation)
            for _ in range(c.depth-1):
                next_q = next_pooled @ values
                propagated = self.backup(torch.stack((reward[memory.live_indices], next_q.max(-1).values), -1)).flatten()
                values = reward.clone()
                values[memory.live_indices] = propagated
        query_kernels = self.kernels(x, memory.source)[self.expert_scope]*freshness[:, None, :]
        query_pooled, denom, unknown = self.pool(query_kernels, identity, allocation)
        q = query_pooled[0] @ values
        expert_mean = torch.einsum('kn,na,nf->kaf', query_kernels[:, 0], identity, observed)/denom[:, 0, :, None]
        mean = query_pooled[0] @ observed
        probabilities = (1-c.exploration)*self.policy_scale(q[:, None]).flatten().softmax(-1)+c.exploration/c.actions
        references = []
        for a in range(c.actions):
            ranked = query_pooled[0, a].topk(min(3, len(memory)))
            references.append([(memory.rows[int(i)]['id'], float(w)) for i, w in zip(ranked.indices, ranked.values) if w > 0])
        return dict(q=q, probabilities=probabilities, outcome_mean=mean, expert_mean=expert_mean,
                    allocation=allocation, loss_state=memory.losses.clone(),
                    unknown_mass=unknown[0], references=references)


class AdaptiveMemory:
    def __init__(self, net):
        self.net = net
        c = net.config
        self.rows, self.ids = [], {}
        self.source = torch.empty(0, c.observation_dim)
        self.action = torch.empty(0, c.actions)
        self.feedback = torch.empty(0, c.outcomes)
        self.live_next = torch.empty(0, c.observation_dim)
        self.live_indices = torch.empty(0, dtype=torch.long)
        self.successor_kernels = torch.empty(len(net.scope_names), 0, 0)
        self.losses = torch.zeros(net.experts)
        self.errors = []

    def __len__(self):
        return len(self.rows)

    @torch.inference_mode()
    def observe(self, event_id, source, action, feedback, next_observation, terminal, prediction):
        row = dict(id=str(event_id), source=list(map(float, source)), action=int(action),
                   feedback=list(map(float, feedback)), next=list(map(float, next_observation)), terminal=bool(terminal))
        if row['id'] in self.ids:
            if self.rows[self.ids[row['id']]] != row:
                raise ValueError('One event ID cannot denote two different actual events')
            return False
        # The supplied predictions were produced before this outcome existed.
        squared_error = (prediction['expert_mean'][:, action]-torch.tensor(row['feedback'])).square()
        error = self.net.error_reduce(squared_error).flatten()
        self.losses = self.net.error_filter(torch.stack((self.losses, error), -1)).flatten()
        self.errors.append(error.tolist())
        x = torch.tensor(row['source'])[None]
        nxt = torch.tensor(row['next'])[None]
        sources = torch.cat((self.source, x))
        column = self.net.kernels(self.live_next, x)
        self.successor_kernels = torch.cat((self.successor_kernels, column), -1)
        if not terminal:
            new_row = self.net.kernels(nxt, sources)
            self.successor_kernels = torch.cat((self.successor_kernels, new_row), 1)
            self.live_next = torch.cat((self.live_next, nxt))
            self.live_indices = torch.cat((self.live_indices, torch.tensor([len(self.rows)])))
        self.source = sources
        self.action = torch.cat((self.action, self.net.action_basis[action][None]))
        self.feedback = torch.cat((self.feedback, torch.tensor(row['feedback'])[None]))
        self.ids[row['id']] = len(self.rows)
        self.rows.append(row)
        return True


def weight_hash(net):
    h = hashlib.sha256()
    for name, value in net.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_model(net, path):
    with open(path, 'xb') as output:
        torch.save(dict(config=asdict(net.config), time_constants=net.time_constants,
                        error_time_constant=net.error_time_constant, eta=net.eta,
                        state_dict=net.state_dict(), origin='explicit_written_weights_no_parameter_training'), output)


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    net = AdaptiveWrittenNet(Config(**saved['config']), saved['time_constants'], saved['error_time_constant'], saved['eta'])
    net.load_state_dict(saved['state_dict'])
    return net
