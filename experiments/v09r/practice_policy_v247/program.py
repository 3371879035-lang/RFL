"""Fixed neural practice router; only actual completed trials enter its memory."""
from pathlib import Path
import importlib.util
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module);return module

old=load_module('v235_practice_backbone',HERE.parent/'adaptive_weight_program_v235/adaptive.py')
shared=load_module('v246_practice_backbone',HERE.parent/'goal_value_credit_v246/program.py')
Config=old.Config
weight_hash=old.weight_hash


def execution_policy(prediction,head):
    if head==0:return prediction['probabilities']
    q=prediction['q'];maximum=(q==q.max()).float()
    return maximum/maximum.sum()


class PracticeRouter(nn.Module):
    def __init__(self,actions=3,outcomes=2,distance_scale=4.,memory_time_constant=32.):
        super().__init__()
        self.actions=actions;self.outcomes=outcomes
        self.distance_scale=distance_scale;self.memory_time_constant=memory_time_constant
        d=actions+outcomes
        self.difference=nn.Linear(2*d,2*d,bias=False)
        self.distance=nn.Linear(2*d,1,bias=False)
        self.age=nn.Linear(1,1,bias=False)
        self.head_match=nn.Bilinear(2,2,1,bias=False)
        self.register_buffer('head_basis',torch.eye(2))
        with torch.no_grad():
            for p in self.parameters():p.zero_()
            eye=torch.eye(d)
            self.difference.weight[:d,:d]=eye;self.difference.weight[:d,d:]=-eye
            self.difference.weight[d:,:d]=-eye;self.difference.weight[d:,d:]=eye
            self.distance.weight.fill_(distance_scale)
            self.age.weight.fill_(1/memory_time_constant)
            self.head_match.weight[0].copy_(torch.eye(2))
        self.requires_grad_(False);self.eval()

    def profile(self,prediction,goal):
        return torch.cat((prediction['probabilities'].sort().values,
                          torch.as_tensor(goal,dtype=torch.float32)))

    @torch.inference_mode()
    def forward(self,profile,memory):
        if not memory.rows:
            return dict(alpha=torch.ones(2),beta=torch.ones(2),evidence=torch.empty(0))
        q=profile[None].expand(len(memory.rows),-1)
        delta=F.relu(self.difference(torch.cat((q,memory.profiles),-1)))
        ages=torch.arange(len(memory.rows)-1,-1,-1,dtype=torch.float32)[:,None]
        w=torch.exp(-self.distance(delta).flatten()-self.age(ages).flatten())
        identity=memory.heads@self.head_match.weight[0]@self.head_basis.T
        alpha=1+(w*memory.outcomes)@identity
        beta=1+(w*(1-memory.outcomes))@identity
        return dict(alpha=alpha,beta=beta,evidence=w)

    def policy(self,prediction,head):
        return execution_policy(prediction,head)


class TrialMemory:
    def __init__(self,router):
        self.router=router;self.rows=[]
        self.profiles=torch.empty(0,router.actions+router.outcomes)
        self.heads=torch.empty(0,2);self.outcomes=torch.empty(0)

    def observe(self,event_id,profile,head,outcome):
        row=dict(id=str(event_id),profile=profile.tolist(),head=int(head),outcome=float(outcome))
        self.rows.append(row)
        self.profiles=torch.cat((self.profiles,profile[None]))
        self.heads=torch.cat((self.heads,self.router.head_basis[head][None]))
        self.outcomes=torch.cat((self.outcomes,torch.tensor([outcome],dtype=torch.float32)))
        return row


def make_backbone(variant,contract):
    c=Config(**contract['model'])
    if variant.startswith('v235'):
        net=old.AdaptiveWrittenNet(c,**contract['adaptation'])
        return net,old.AdaptiveMemory(net),'age_only'
    net=shared.ValueProgram(c,**contract['adaptation'],shared_strength=contract['shared_strength'],reference_index=contract['reference_index'])
    return net,shared.ValueMemory(net),'goal_now'


def save_router(router,path):
    with Path(path).open('xb') as f:
        torch.save(dict(config=dict(actions=router.actions,outcomes=router.outcomes,
            distance_scale=router.distance_scale,memory_time_constant=router.memory_time_constant),
            state_dict=router.state_dict()),f)


def load_router(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=PracticeRouter(**d['config']);net.load_state_dict(d['state_dict']);return net
