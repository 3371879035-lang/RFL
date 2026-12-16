"""Real full-continuation trials teach a proposal; ordinary learning is never vetoed."""
import base64
import copy
import gzip
import json
import math
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from core import (Environment,Network,LegacyNetwork,advance_recent,GROUPS,HORIZONS,MemoryBank,packed,tensors,node,reward,
                  utility,action_scores,seed_for,fingerprint,write_json,policy_probabilities,expected_policy_value,q_policy_objective)

@dataclass
class Transition:
    source: tuple
    action: int
    next: tuple
    facts: np.ndarray
    terminal: bool
    labels: np.ndarray
    mask: np.ndarray
    actual_return: float | None = None

class State:
    def __init__(self,seed,group):
        torch.manual_seed(seed)
        self.net=LegacyNetwork() if group=='Q-reference' else Network(temporal=group.startswith('temporal'))
        self.target=copy.deepcopy(self.net).eval()
        self.optimizer=torch.optim.Adam(self.net.parameters(),lr=3e-4)
        self.updates=0

    def clone(self):
        return copy.deepcopy(self)

def observation_wire(ob):
    return dict(image_bits=base64.b64encode(np.packbits(ob[0]).tobytes()).decode('ascii'),
                vector=ob[1].tolist(),legal=np.flatnonzero(ob[2]).tolist())

def aggregate_adoption(differences):
    return float(np.mean(differences)) > 0.

def signed_preference(gap, delta):
    return abs(delta) * F.softplus(-math.copysign(1., delta) * gap)


def proposal_probabilities(predicted,eligible):
    logits=predicted-eligible.sum(-1).float().log()[:,None]
    p=logits.masked_fill(~eligible,-torch.inf).flatten().softmax(0).double().numpy()
    return p/p.sum()

class Agent:
    def __init__(self,domain,seed,group,bank):
        self.domain=domain; self.seed=seed; self.group=group; self.bank=bank
        self.state=State(seed,group)
        self.replay=[]
        self.effects=[]
        self.memory_bank=MemoryBank(); self.memory=self.memory_bank.view()
        self.next_episode=0
        self.steps=0; self.updates=0; self.event_index=0
        self.recent=(); self.env=None; self.episode_rows=[]; self.sources=[]; self.failed_sources=[]
        self.rng=np.random.default_rng(seed_for(seed,domain,'behavior'))
        self.counts=dict(real_trials=0,trial_steps=0,student_tests=0,
                         student_pass=0,sleep_updates=0,ordinary_updates=0,
                         reward_packets=0,fact_labels=0,actual_return_labels=0,effect_pairs=0,effect_negative_or_zero=0,
                         actual_steps=0,ordinary_steps=0,gate_steps=0,actual_episodes=0)
        self.logs=[]; self.raw=None; self.round=0
        self.greedy_evaluation=False; self.last_decision=None

    def scores(self,state,source):
        with torch.no_grad():
            b=tensors([source]); o=state.net(b)
            s=action_scores(o,self.group,b[1])[0].masked_fill(~b[2][0],-1e9)
        return s.numpy(),o

    def choose(self,state,source,epsilon,rng):
        scores,_=self.scores(state,source)
        valid=np.flatnonzero(source[2])
        sampled=self.group not in ('Q-reference','temporal-AWR') and not self.greedy_evaluation
        if sampled:
            base=policy_probabilities(torch.from_numpy(scores),torch.from_numpy(source[2])).double().numpy()
        else:
            base=np.zeros(16,np.float64);base[int(scores.argmax())]=1.
        probs=(1-epsilon)*base+epsilon*source[2]/len(valid)
        probs=probs.astype(np.float64);probs/=probs.sum()
        if sampled:
            action=int(rng.choice(16,p=probs))
        else:
            # Identical RNG/action semantics to the retained Q and old actor controls.
            action=int(rng.choice(valid)) if rng.random()<epsilon else int(scores.argmax())
        self.last_decision=dict(rule='categorical' if sampled else 'epsilon_greedy',epsilon=float(epsilon),
                                probabilities=probs.tolist(),action=action,chosen_probability=float(probs[action]),forced=False)
        return action

    def forced_decision(self,action):
        probs=np.zeros(16,np.float64);probs[action]=1.
        self.last_decision=dict(rule='trial_intervention',epsilon=0.,probabilities=probs.tolist(),action=int(action),chosen_probability=1.,forced=True)

    def append_transition(self,source,action,nxt,facts,done,episode_rows):
        tr=Transition(source,action,nxt,facts.copy(),bool(done),np.zeros((4,4),np.float32),np.zeros(4,bool))
        self.replay.append(tr); episode_rows.append(tr)
        n=len(episode_rows)
        for k,h in enumerate(HORIZONS):
            starts=[n-h] if n>=h else []
            if done: starts.extend(range(max(0,n-h+1),n))
            for start in starts:
                r=episode_rows[start]
                r.labels[k]=np.sum([x.facts for x in episode_rows[start:n]],axis=0)
                r.mask[k]=True; self.counts['fact_labels']+=1
        if done:
            remaining=np.zeros(4,np.float32)
            for r in reversed(episode_rows):
                remaining+=r.facts
                r.actual_return=utility(self.domain,remaining)
                self.counts['actual_return_labels']+=1

    def actual_step(self,env,memory,state,action,purpose,episode_rows,episode_id,recent=()):
        before=env.observation(); src=packed(before,memory,recent)
        decision=self.last_decision
        assert decision is not None and decision['action']==action
        nxt,facts,done,raw=env.step(action)
        eid=f'{self.domain}/{self.seed}/{self.group}/{self.event_index}'
        self.event_index+=1; self.steps+=1; self.counts['actual_steps']+=1
        key='ordinary_steps' if purpose=='ordinary' else ('trial_steps' if purpose=='trial' else 'gate_steps')
        self.counts[key]+=1
        self.counts['reward_packets']+=1
        nextmem=memory.extend(eid,node(before,action,nxt,facts,done))
        next_recent=advance_recent(recent,before,action)
        self.append_transition(src,action,packed(nxt,nextmem,next_recent),facts,done,episode_rows)
        if done: self.counts['actual_episodes']+=1
        if self.raw:
            self.raw.write(json.dumps(dict(id=eid,episode=episode_id,purpose=purpose,source=observation_wire(before),
                memory_view=memory.descriptor(),recent=[dict(image_bits=base64.b64encode(np.packbits(im).tobytes()).decode('ascii'),vector=v.tolist(),action=a) for im,v,a in recent],action=action,next=observation_wire(nxt),facts=facts.tolist(),
                terminal=done,observation_result=raw,decision=decision),separators=(',',':'),allow_nan=False)+'\n')
        return nextmem,facts,done,next_recent

    def ordinary(self,n):
        for _ in range(n):
            self.memory=self.memory_bank.view()
            if self.env is None or self.env.done:
                self.env=Environment(self.domain,self.bank,self.seed,'train',self.next_episode)
                self.next_episode+=1; self.episode_rows=[]; self.sources=[]; self.recent=()
            src=packed(self.env.observation(),self.memory,self.recent)
            a=self.choose(self.state,src,max(.1,.5-.4*self.steps/30000),self.rng)
            self.sources.append(dict(env=self.env.clone(),action=a,recent=self.recent))
            self.memory,_,done,self.recent=self.actual_step(self.env,self.memory,self.state,a,'ordinary',self.episode_rows,f'train/{self.next_episode-1}',self.recent)
            self.memory=self.memory_bank.view()
            if done and not self.env.success:
                self.failed_sources.extend(self.sources)

    def update(self,state,indices,preference=None,kind='ordinary'):
        rows=[self.replay[int(i)] for i in indices]
        b=tensors([r.source for r in rows],sample_key=state.updates)
        nb=tensors([r.next for r in rows],sample_key=state.updates)
        actions=torch.tensor([r.action for r in rows]); ii=torch.arange(len(rows))
        out=state.net(b); loss=torch.zeros(())
        info={}
        rr=torch.tensor([reward(self.domain,r.facts,r.terminal,False) for r in rows],dtype=torch.float32)
        done=torch.tensor([r.terminal for r in rows],dtype=torch.float32)
        q_policy='Qpolicy' in self.group
        with torch.no_grad():
            if q_policy:
                target_out=state.target(nb)
                target_pi=policy_probabilities(target_out['policies'][:,1],nb[2])
                target=expected_policy_value(target_pi,target_out['q'])
            else:
                online=state.net(nb)['q'].masked_fill(~nb[2],-1e9)
                target=state.target(nb)['q'][ii,online.argmax(-1)]
            y=rr+.99*(1-done)*target
        td=.5*F.mse_loss(out['q'][ii,actions],y) if q_policy else F.smooth_l1_loss(out['q'][ii,actions],y)
        loss=loss+td; info['td']=float(td.detach())
        m=out['measurements'][ii,actions]
        labels=torch.from_numpy(np.stack([r.labels for r in rows]))
        mask=torch.from_numpy(np.stack([r.mask for r in rows]))
        # Keep the inherited factual heads for the capacity-matched comparison.
        boot=torch.stack([((torch.arange(len(rows))+state.updates+j*3)%5)!=j for j in range(3)],1)
        weight=(mask[:,None,:,None]&boot[:,:,None,None]).float()
        error=F.smooth_l1_loss(m,labels[:,None].expand_as(m),reduction='none')
        factual=(error*weight).sum()/(weight.sum()*4).clamp_min(1)
        loss=loss+factual; info['factual']=float(factual.detach())
        completed=[j for j,r in enumerate(rows) if r.actual_return is not None]
        if completed:
            target=torch.tensor([rows[j].actual_return for j in completed],dtype=torch.float32)
            observed=out['effect'][completed,actions[completed]]
            measured_return=F.smooth_l1_loss(observed,target)
            loss=loss+.1*measured_return;info['actual_return']=float(measured_return.detach())
            if self.group!='Q-reference':
                value=out['value'][completed]
                vloss=F.smooth_l1_loss(value,target)
                loss=loss+vloss
                info.update(value=float(vloss.detach()),value_mae=float((value.detach()-target).abs().mean()))
                if not q_policy:
                    advantage=target-value.detach()
                    logits=out['policies'][completed].masked_fill(~b[2][completed,None,:],-1e9)
                    selected=actions[completed,None,None].expand(-1,3,1)
                    nll=-logits.log_softmax(-1).gather(-1,selected).squeeze(-1)
                    weights=(advantage.softmax(0)*len(completed)).detach()
                    actor=(nll.mean(-1)*weights).mean()
                    loss=loss+actor
                    info.update(actor=float(actor.detach()),positive_fraction=float((advantage>0).float().mean()),
                        awr_effective_fraction=float(weights.sum().square()/(weights.square().sum()*len(completed))))
        if q_policy:
            actor,pi,values=q_policy_objective(out,b[2])
            loss=loss+actor
            entropy=-(pi[:,1]*out['policies'][:,1].masked_fill(~b[2],-1e9).log_softmax(-1)).sum(-1).mean()
            info.update(actor=float(actor.detach()),deploy_expected_q=float(values[:,1].detach().mean()),
                        actor_entropy=float(entropy.detach()))
        if self.effects:
            pair=self.effects[state.updates%len(self.effects)]
            po=state.net(tensors([pair['source']]))
            ep=po['effect'][0,pair['alternative']]-po['effect'][0,pair['baseline']]
            effect=F.smooth_l1_loss(ep,torch.tensor(pair['delta'],dtype=torch.float32))
            loss=loss+.1*effect; info['effect']=float(effect.detach())
        if preference is not None:
            pb=tensors([preference['source']]); po=state.net(pb)
            ps=action_scores(po,self.group,pb[1])[0]
            gap=ps[preference['alternative']]-ps[preference['baseline']]
            delta=preference['delta']
            pref=signed_preference(gap,delta)
            loss=loss+.2*pref; info['preference']=float(pref.detach())
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite actual-data loss')
        state.optimizer.zero_grad(set_to_none=True); loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(state.net.parameters(),5.)
        info.update(preclip_grad_norm=float(norm),clip_applied=int(norm>5.))
        state.optimizer.step(); state.updates+=1; self.updates+=1
        if state.updates%64==0: state.target.load_state_dict(state.net.state_dict())
        self.counts[{'ordinary':'ordinary_updates','sleep':'sleep_updates'}[kind]]+=1
        self.logs.append(dict(kind='optimizer',stage=kind,update=self.updates,loss=float(loss.detach()),parts=info))

    def batches(self,n,stage):
        rng=np.random.default_rng(seed_for(self.seed,self.domain,self.round,stage,'minibatches'))
        return [rng.integers(0,len(self.replay),size=32) for _ in range(n)]

    def actual_roll(self,env,state,memory,purpose,episode_id,maxsteps=None,first=None,recent=(),action_seed=None):
        episode_rows=[]; total=np.zeros(4,np.float32)
        rng=self.rng if action_seed is None else np.random.default_rng(action_seed)
        for t in range(maxsteps or (256 if self.domain=='pursuit' else 6)):
            src=packed(env.observation(),memory,recent)
            if t==0 and first is not None:
                a=first;self.forced_decision(a)
            else:
                a=self.choose(state,src,0.,rng)
            memory,facts,done,recent=self.actual_step(env,memory,state,a,purpose,episode_rows,episode_id,recent)
            total+=facts
            if done: break
        return utility(self.domain,total),env.result()

    def full_gate(self,candidate,reference,stage):
        vals=[]; results=[]
        base_memory=self.memory_bank.view()
        for rep in range(2):
            idx=(self.round-1)*8+(0 if stage=='teacher' else 4)+rep
            env=Environment(self.domain,self.bank,self.seed,'v233-dev',idx)
            key=seed_for(self.seed,self.domain,self.round,stage,rep,'paired-noise')
            action_seed=None if self.group in ('Q-reference','temporal-AWR') else seed_for(key,'action-crn')
            u0,r0=self.actual_roll(env.clone(key),reference,base_memory,'gate',f'{stage}/{idx}/reference',action_seed=action_seed)
            u1,r1=self.actual_roll(env.clone(key),candidate,base_memory,'gate',f'{stage}/{idx}/candidate',action_seed=action_seed)
            vals.append(u1-u0); results.append(dict(reference=r0,candidate=r1))
        passed=aggregate_adoption(vals)
        self.counts[stage+'_tests']+=1
        self.counts[stage+'_pass']+=int(passed)
        self.logs.append(dict(kind='full_task_gate',stage=stage,differences=vals,passed=passed,results=results,
                              candidate=fingerprint(candidate.net),reference=fingerprint(reference.net)))
        return passed

    def investigate(self):
        if not self.failed_sources: return
        chosen=self.rng.choice(len(self.failed_sources),min(16,len(self.failed_sources)),replace=False)
        options=[self.failed_sources[int(i)] for i in chosen]
        knowledge=self.memory_bank.view()
        sources=[packed(c['env'].observation(),knowledge,c['recent']) for c in options]
        with torch.no_grad():
            batch=tensors(sources); out=self.state.net(batch)
            baselines=action_scores(out,self.group,batch[1]).masked_fill(~batch[2],-1e9).argmax(-1)
            predicted=out['effect']-out['effect'].gather(1,baselines[:,None])
            eligible=batch[2].clone();eligible[torch.arange(len(sources)),baselines]=False
        explore=self.rng.random()<.2
        if not explore:
            # p0 is uniform over sources, then over each source's legal alternatives.
            probabilities=proposal_probabilities(predicted,eligible)
            flat=int(self.rng.choice(len(probabilities),p=probabilities))
            which,alternative=divmod(flat,16)
        else:
            which=int(self.rng.integers(len(options)))
            alternative=int(self.rng.choice(np.flatnonzero(eligible[which].numpy())))
        c=options[which]; baseline=int(baselines[which]); source=sources[which]
        estimate=float(predicted[which,alternative])
        differences=[]
        for rep in range(2):
            key=seed_for(self.seed,self.domain,self.round,'source-pair',rep)
            action_seed=None if self.group in ('Q-reference','temporal-AWR') else seed_for(key,'action-crn')
            values=[]
            for a in (baseline,alternative):
                value,_=self.actual_roll(c['env'].clone(key),self.state,knowledge,'trial',
                       f'trial/{self.round}/{rep}/{a}',first=a,recent=c['recent'],action_seed=action_seed)
                self.counts['real_trials']+=1; values.append(value)
            differences.append(values[1]-values[0])
        pair=dict(source=source,baseline=baseline,alternative=alternative,delta=float(np.mean(differences)))
        self.effects.append(pair); self.counts['effect_pairs']+=1
        self.counts['effect_negative_or_zero']+=int(pair['delta']<=0)
        self.logs.append(dict(kind='actual_pair',baseline=baseline,alternative=alternative,differences=differences,
                              delta=pair['delta'],source=observation_wire(c['env'].observation()),
                              memory_view=knowledge.descriptor(),source_policy=fingerprint(self.state.net),
                              source_step=c['env'].steps,available_failed_sources=len(self.failed_sources),
                              selected_global_index=int(chosen[which]),predicted_gain_before_trial=estimate,
                              selection='soft-learned' if not explore else 'random',
                              horizon='complete_remaining_episode',knowledge='available_before_new_trial'))
        # Both signs and zero are factual evidence. Only the signed preference is zero at D=0.
        if self.group.endswith('-open'):
            for indices in self.batches(8,'sleep'):
                self.update(self.state,indices,preference=pair,kind='sleep')
            self.logs.append(dict(kind='direct_practice_update',delta=pair['delta'],updates=8,extra_approval_tests=0))
            return
        student=self.state.clone(); ordinary=self.state.clone()
        for indices in self.batches(8,'sleep'):
            self.update(student,indices,preference=pair,kind='sleep')
            self.update(ordinary,indices)
        self.state=student if self.full_gate(student,ordinary,'student') else ordinary

    def train_round(self,directory,round_index,steps=4096,updates=256):
        self.round=round_index; self.logs=[]
        start_steps=self.steps; start_updates=self.updates; before=fingerprint(self.state.net)
        path=directory/f'round{round_index:04d}_{self.group}.jsonl.gz'
        with gzip.open(path,'xt',encoding='utf-8',compresslevel=2) as output:
            self.raw=output
            self.ordinary(min(1024,steps//4))
            for indices in self.batches(min(160,updates-32),'warm'):
                self.update(self.state,indices)
            self.investigate()
            remaining=steps-(self.steps-start_steps)
            if remaining<0: raise RuntimeError('Real interaction quota exceeded')
            self.ordinary(remaining)
            remaining_updates=updates-(self.updates-start_updates)
            if remaining_updates<0: raise RuntimeError('Optimizer quota exceeded')
            for indices in self.batches(remaining_updates,'finish'):
                self.update(self.state,indices)
            output.write(json.dumps(dict(kind='round_log',events=self.logs),separators=(',',':'),allow_nan=False)+'\n')
        self.raw=None
        assert self.steps-start_steps==steps and self.updates-start_updates==updates
        return dict(group=self.group,round=round_index,steps=self.steps,updates=self.updates,counts=dict(self.counts),
                    before=before,after=fingerprint(self.state.net),replay=len(self.replay),memory=len(self.memory),
                    events=len(self.logs),last_losses=[x for x in self.logs if x['kind']=='optimizer'][-5:])

    def evaluate(self,n,epsilon=0.,phase='v233-report',execution='deploy'):
        # No replay, optimization, investigations or cross-evaluation-episode memory transfer.
        previous=self.greedy_evaluation;self.greedy_evaluation=(execution=='greedy')
        rows=[]; action_counts=np.zeros(16,np.int64)
        rng=np.random.default_rng(seed_for(self.seed,self.domain,'fixed-evaluation',epsilon))
        before=fingerprint(self.state.net)
        for index in range(n):
            env=Environment(self.domain,self.bank,self.seed,phase,index)
            evaluation_bank=self.memory_bank.fork()
            memory=evaluation_bank.view(); recent=()
            while not env.done:
                ob=env.observation(); src=packed(ob,memory,recent)
                a=self.choose(self.state,src,epsilon,rng); action_counts[a]+=1
                nxt,f,done,_=env.step(a)
                memory=memory.extend(f'evaluation/{index}/{env.steps}',node(ob,a,nxt,f,done))
                recent=advance_recent(recent,ob,a)
            rows.append(env.result())
        self.greedy_evaluation=previous
        assert before==fingerprint(self.state.net)
        return dict(episodes=n,epsilon=epsilon,execution=execution,successes=sum(int(r['success']) for r in rows),
                    mean_score=float(np.mean([r['score'] for r in rows])),mean_steps=float(np.mean([r['steps'] for r in rows])),
                    mean_distance=float(np.mean([r['distance'] for r in rows])) if self.domain=='generic' else None,
                    actions=action_counts.tolist(),rows=rows,model=before,training_steps=self.steps)

    def checkpoint(self):
        return dict(group=self.group,domain=self.domain,seed=self.seed,network=self.state.net.state_dict(),
                    target=self.state.target.state_dict(),optimizer=self.state.optimizer.state_dict(),
                    memory_ids=self.memory_bank.ids,memory_nodes=self.memory_bank.nodes,steps=self.steps,updates=self.updates,counts=self.counts,
                    independent_evidence_events=self.event_index,resume_supported=False)
