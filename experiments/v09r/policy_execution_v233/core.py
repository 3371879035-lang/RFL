"""Compact, directly trainable action values and actual-event memory."""
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src'))

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj

P = module('pursuit_kernel_v233_import_v198', HERE.parent / 'overnight_five_arm_v198/world.py')
G = module('generic_physics_v233_import_v226', HERE.parent / 'eight_hour_comparison_v226/task.py')
GROUPS = ('Q-reference','temporal-AWR','temporal-AWR-sampled','temporal-Qpolicy-sampled','temporal-Qpolicy-open')
HORIZONS = (1, 4, 16, 64)
NODE = 101
READ_BUDGET = 64

def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'little')

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def fingerprint(net):
    h = hashlib.sha256()
    for k, v in net.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class Environment:
    """Only observe/step outputs are passed to learners; private state is executor-owned."""
    def __init__(self, domain, bank, seed, phase, index):
        self.domain = domain
        self.env = P.World(bank, seed, phase, index) if domain == 'pursuit' else G.Task(seed, phase, index)
        self.branch = 0
        self.done = False
        self.steps = 0
        self.pickups = 0
        self.success = False
        self.distance = None

    def observation(self):
        vector = np.zeros(40, np.float32)
        if self.domain == 'pursuit':
            ob = self.env.observe()
            vector[:32] = ob.scalar
            vector[32:36] = (.96, 10., 0., 0.)
            return ob.image.copy(), vector, ob.legal.copy()
        vector[:16] = self.env.observation()
        vector[32:36] = (0., 0., 1., 1.)
        return np.zeros((5,21,21), np.uint8), vector, np.arange(16) < 5

    def step(self, action):
        if self.domain == 'pursuit':
            _, f = self.env.step(action)
            self.done = f.captured or f.completed
            self.success = bool(f.completed)
            self.pickups += f.pickup
            facts = np.array((1/64, f.pickup/10, float(f.completed), 0.), np.float32)
            raw = dict(captured=bool(f.captured), completed=bool(f.completed), pickup=int(f.pickup), buff_pickup=int(f.buff_pickup))
        else:
            f = self.env.execute(action, branch=self.branch)
            self.done = bool(f['terminal']); self.success = bool(f['goal_met'])
            self.distance = G.distance(f['next_observation'])
            quality = 1/(1+self.distance) if self.done else 0.
            facts = np.array((1/64, 0., float(self.success), quality), np.float32)
            raw = dict(success=self.success, terminal=self.done, distance=self.distance,
                       feedback=list(f['feedback']), feedback_mask=list(f['feedback_mask']))
        self.steps += 1
        return self.observation(), facts, self.done, raw

    def result(self):
        return dict(steps=self.steps, success=self.success, score=1.5*self.steps+100*self.pickups if self.domain=='pursuit' else float(self.success),
                    distance=self.distance, pickups=self.pickups)

    def clone(self, noise_key=None):
        new = copy.copy(self)
        if self.domain == 'pursuit':
            new.env = copy.copy(self.env)
            for key in ('hero','treasures','treasure_alive','buffs','buff_ready','monsters'):
                setattr(new.env,key,getattr(self.env,key).copy())
            new.env.trajectory = list(self.env.trajectory)
            if noise_key is not None:
                new.env.uniform = self.env.uniform.copy()
                new.env.uniform[self.env.t:] = np.random.default_rng(noise_key).random(new.env.uniform[self.env.t:].shape)
        else:
            new.env = copy.deepcopy(self.env)
            if noise_key is not None:
                new.branch = int(noise_key)
        return new

def reward(domain, facts, terminal, punishment):
    positive = .96*float(facts[0])+10*float(facts[1]) if domain=='pursuit' else float(facts[2]+facts[3])
    return positive - float(punishment and terminal and not facts[2])

def utility(domain, facts):
    return float(facts @ np.array((.96,10.,0.,0.) if domain=='pursuit' else (0.,0.,1.,1.)))

def node(ob, action, nxt, facts, done):
    a = np.eye(16,dtype=np.float32)[action]
    return np.concatenate((ob[1],a,nxt[1],facts,np.array([done],np.float32)))

class MemoryBank:
    """Each actual event once. Views carry chronology, not copies of the past."""
    def __init__(self):
        self.ids=[]; self.nodes=[]; self.lookup={}

    def add(self, event_id, value):
        if event_id in self.lookup:
            index=self.lookup[event_id]
            if not np.array_equal(self.nodes[index],value):
                raise ValueError('Conflicting physical content for the same actual event')
            return index
        index=len(self.nodes); self.lookup[event_id]=index
        self.ids.append(event_id); self.nodes.append(np.asarray(value,np.float32).copy())
        return index

    def view(self):
        return MemoryView(self,len(self.nodes),())

    def fork(self):
        result=MemoryBank()
        result.ids=list(self.ids); result.nodes=list(self.nodes); result.lookup=dict(self.lookup)
        return result  # Immutable stored node arrays are shared; appends stay local.

class MemoryView:
    def __init__(self, bank, frontier, extra):
        self.bank=bank; self.frontier=frontier; self.extra=extra

    def __len__(self):
        return self.frontier+len(self.extra)

    def indices(self):
        return list(range(self.frontier))+list(self.extra)

    def event_ids(self):
        return [self.bank.ids[i] for i in self.indices()]

    def descriptor(self):
        # Prefix and branch indices reconstruct the exact causal read frontier.
        return dict(frontier=self.frontier,extra=list(self.extra))

    def extend(self,event_id,value):
        index=self.bank.add(event_id,value)
        if index<self.frontier or index in self.extra: return self
        return MemoryView(self.bank,self.frontier,self.extra+(index,))

    def arrays(self, budget=READ_BUDGET, sample_key=0):
        size=len(self)
        if budget is not None and size>budget:
            rng=np.random.default_rng(seed_for(self.frontier,self.extra,sample_key,'global-memory-read'))
            positions=sorted(rng.choice(size,budget,replace=False))
            indices=[int(i) if i<self.frontier else self.extra[int(i)-self.frontier] for i in positions]
        else:
            indices=self.indices()
        data=np.stack([self.bank.nodes[i] for i in indices]) if indices else np.zeros((0,NODE),np.float32)
        return data,[self.bank.ids[i] for i in indices]

def advance_recent(recent, ob, action):
    return (recent + ((ob[0], ob[1], int(action)),))[-3:]

def packed(ob, view, recent=()):
    return (ob[0],ob[1],ob[2],view,tuple(recent))

def tensors(rows, read_budget=READ_BUDGET, sample_key=0):
    arrays=[r[3].arrays(read_budget,sample_key)[0] for r in rows]
    size=max(map(len,arrays))
    memory=np.zeros((len(rows),size,NODE),np.float32);valid=np.zeros((len(rows),size),bool)
    for i,a in enumerate(arrays):
        memory[i,:len(a)]=a;valid[i,:len(a)]=True
    sequences=[]
    for r in rows:
        tokens=list(r[4])+[(r[0],r[1],16)]
        tokens=[tokens[0]]*(4-len(tokens))+tokens
        sequences.append(tokens)
    return (torch.from_numpy(np.stack([r[0] for r in rows])),
            torch.from_numpy(np.stack([r[1] for r in rows])),
            torch.from_numpy(np.stack([r[2] for r in rows])),
            torch.from_numpy(memory),torch.from_numpy(valid),
            torch.from_numpy(np.stack([[t[0] for t in seq] for seq in sequences])),
            torch.from_numpy(np.stack([[t[1] for t in seq] for seq in sequences])),
            torch.tensor([[t[2] for t in seq] for seq in sequences]))

class LegacyNetwork(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.image = nn.Sequential(nn.Conv2d(5,8,3,2),nn.ReLU(),nn.Conv2d(8,16,3,2),nn.ReLU(),nn.Flatten(),nn.Linear(256,width),nn.ReLU())
        self.vector = nn.Sequential(nn.Linear(40,width),nn.ReLU())
        self.current = nn.Sequential(nn.Linear(2*width,width),nn.ReLU())
        self.node_encoder = nn.Sequential(nn.Linear(NODE,width),nn.ReLU(),nn.Linear(width,width))
        self.query = nn.Linear(width,width,bias=False)
        self.key = nn.Linear(width,width,bias=False)
        self.null = nn.Parameter(torch.zeros(1,1,width))
        self.applicability = nn.Sequential(nn.Linear(2*width,width//2),nn.ReLU(),nn.Linear(width//2,1),nn.Sigmoid())
        self.fusion = nn.Sequential(nn.Linear(2*width,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
        self.q = nn.Linear(width,16)
        self.action_embedding = nn.Embedding(16,width)
        self.facts = nn.Linear(width,3*len(HORIZONS)*4)
        self.effect = nn.Linear(width,16)

    def encode(self, image, vector, legal, memory, valid):
        current = self.current(torch.cat((self.image(image.float()),self.vector(vector)), -1))
        encoded = self.node_encoder(memory)
        encoded = torch.cat((encoded,self.null.expand(len(current),-1,-1)),1)
        valid = torch.cat((valid,torch.ones((len(current),1),dtype=torch.bool)),1)
        logits = torch.einsum('bd,bmd->bm',self.query(current),self.key(encoded))/current.shape[-1]**.5
        weights = logits.masked_fill(~valid,-1e9).softmax(-1)
        read = torch.einsum('bm,bmd->bd',weights,encoded)
        gate = self.applicability(torch.cat((current,read),-1))
        z = self.fusion(torch.cat((current,gate*read),-1)) + current
        return z,weights,gate

    def forward(self, batch):
        z,w,g = self.encode(*batch[:5])
        h = F.gelu(z[:,None,:]+self.action_embedding.weight[None])
        m = self.facts(h).reshape(len(z),16,3,len(HORIZONS),4)
        return dict(q=self.q(z),measurements=m,effect=self.effect(z),attention=w,gate=g)

class Network(LegacyNetwork):
    """Ordered recent experience + long event memory + directly trained actor."""
    def __init__(self, temporal, width=128):
        super().__init__(width)
        self.temporal=temporal
        self.past_action=nn.Embedding(17,width)
        self.sequence=nn.GRU(width,width,batch_first=True)
        self.condition=nn.Embedding(3,width)  # negative, neutral, positive
        self.actor=nn.Sequential(nn.Linear(width,width),nn.ReLU(),nn.Linear(width,16))
        self.value=nn.Linear(width,1)

    def forward(self,batch):
        image,vector,legal,memory,valid,images,vectors,actions=batch
        B=len(vector)
        if not self.temporal:
            images=image[:,None].expand(-1,4,-1,-1,-1)
            vectors=vector[:,None].expand(-1,4,-1)
            actions=torch.full_like(actions,16)
        tokens=self.current(torch.cat((self.image(images.reshape(-1,5,21,21).float()),
                                       self.vector(vectors.reshape(-1,40))),-1)).reshape(B,4,-1)
        _,hidden=self.sequence(tokens+self.past_action(actions))
        current=self.current(torch.cat((self.image(image.float()),self.vector(vector)),-1))+hidden[0]
        encoded=self.node_encoder(memory)
        encoded=torch.cat((encoded,self.null.expand(B,-1,-1)),1)
        valid=torch.cat((valid,torch.ones((B,1),dtype=torch.bool)),1)
        logits=torch.einsum('bd,bmd->bm',self.query(current),self.key(encoded))/current.shape[-1]**.5
        weights=logits.masked_fill(~valid,-1e9).softmax(-1)
        read=torch.einsum('bm,bmd->bd',weights,encoded)
        gate=self.applicability(torch.cat((current,read),-1))
        z=self.fusion(torch.cat((current,gate*read),-1))+current
        h=F.gelu(z[:,None]+self.action_embedding.weight[None])
        facts=self.facts(h).reshape(B,16,3,len(HORIZONS),4)
        policies=self.actor(F.gelu(z[:,None]+self.condition.weight[None]))
        return dict(q=self.q(z),measurements=facts,effect=self.effect(z),attention=weights,gate=gate,
                    policies=policies,value=self.value(z).squeeze(-1))

def action_scores(out, group, vector):
    if group=='Q-reference': return out['q']
    return out['policies'][:,2 if group.endswith('conditional') else 1]

def count_parameters(net):
    return sum(p.numel() for p in net.parameters())


def policy_probabilities(logits, legal):
    """The distribution both trained and actually sampled; zero on illegal actions."""
    return logits.masked_fill(~legal,-1e9).softmax(-1)

def expected_policy_value(probabilities, q):
    return (probabilities*q).sum(-1)

def q_policy_objective(out, legal):
    probabilities=policy_probabilities(out['policies'],legal[:,None,:])
    values=expected_policy_value(probabilities,out['q'].detach()[:,None,:])
    return -values.mean(),probabilities,values
