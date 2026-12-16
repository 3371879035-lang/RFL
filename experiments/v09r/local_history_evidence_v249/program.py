"""One frozen value kernel; two history reads scored by real, subsequently observed outcomes."""
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
V248 = HERE.parent / 'outcome_practice_v248'
spec = importlib.util.spec_from_file_location('v249_parent_value', V248 / 'program.py')
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
CHECKPOINT = V248 / 'run1' / 'outcome_net.pt'


def score_difference(y, short, long):
    return y*(short.log()-long.log()) + (1-y)*(torch.log1p(-short)-torch.log1p(-long))


class EvidenceRead(nn.Module):
    """No task identifier, clock of an announced change, or unexecuted result in the input."""
    def __init__(self, core, short=4., score_age=12.):
        super().__init__()
        self.core = core
        self.other_rates = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.other_rates.weight[:, 0] = torch.tensor([1/short, 1/score_age])
        self.requires_grad_(False)
        self.eval()

    @torch.inference_mode()
    def forward(self, observation, goal, memory, *, feedback=True):
        c = self.core
        if not memory.episodes:
            half = torch.full((c.config['actions'],), .5)
            return dict(mean=half, long=half, short=half, short_share=half, log_odds=torch.zeros_like(half))
        q = torch.as_tensor(observation, dtype=torch.float32)[None].expand_as(memory.source)
        g = torch.as_tensor(goal, dtype=torch.float32)[None].expand_as(memory.returns)
        diff = c.difference(torch.cat((q, memory.source), -1)).relu()
        k = torch.exp(-c.distance(diff))
        match = memory.actions @ c.action_match.weight[0] @ c.action_basis.T
        k = k*match
        episode_mass = torch.zeros(len(memory.episodes), c.config['actions'])
        episode_mass.index_add_(0, memory.episode_index, k)
        u = k/episode_mass.clamp_min(1)[memory.episode_index]
        age = (len(memory.episodes)-1-memory.episode_index).float()[:, None]
        other_decay = torch.exp(-self.other_rates(age))
        y = c.goal_readout(memory.returns, g).flatten()

        def mean(decay):
            w = u*decay
            aa = 1 + w.T @ y
            bb = 1 + w.T @ (1-y)
            return aa/(aa+bb)

        long = mean(torch.exp(-c.age(age)))
        short = mean(other_decay[:, :1])
        goal_match = torch.exp(-c.config['distance_scale']*(memory.score_goals-g).abs().sum(-1))
        log_odds = (u*other_decay[:, 1:2]).T @ (goal_match*memory.deltas)
        share = log_odds.sigmoid() if feedback else torch.full_like(log_odds, .5)
        return dict(mean=(1-share)*long + share*short, long=long, short=short,
                    short_share=share, log_odds=log_odds)


class EvidenceMemory(old.OutcomeMemory):
    def __init__(self, core):
        super().__init__(core)
        self.deltas = torch.empty(0)
        self.score_goals = torch.empty(0, core.config['outcomes'])
        self.pending_predictions = []

    @torch.inference_mode()
    def observe_scored(self, event, goal, prediction):
        a = event['action']
        self.pending_predictions.append((prediction['short'][a].item(), prediction['long'][a].item(),
                                         torch.as_tensor(goal, dtype=torch.float32).clone()))
        completed = super().observe(event)
        if completed is None:
            return None
        sp, lp, gs = zip(*self.pending_predictions)
        gs = torch.stack(gs)
        y = (self.returns[-len(gs):]*gs).sum(-1)
        d = score_difference(y, torch.tensor(sp), torch.tensor(lp))
        self.deltas = torch.cat((self.deltas, d))
        self.score_goals = torch.cat((self.score_goals, gs))
        self.pending_predictions.clear()
        return dict(ids=completed['event_ids'], targets=y.tolist(), deltas=d.tolist())


def load_candidate(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    net = EvidenceRead(old.OutcomeValueNet(**state['core_config']), state['short'], state['score_age'])
    net.load_state_dict(state['state_dict'])
    return net
