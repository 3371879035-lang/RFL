"""NumPy equations only; no learner, environment or PyTorch imports."""
import numpy as np

def value_posterior(observation,goal,episodes,actions=3):
    if not episodes:return np.ones(actions),np.ones(actions),np.zeros(actions)
    alpha=np.ones(actions);beta=np.ones(actions);mass=np.zeros(actions)
    x=np.asarray(observation,dtype=np.float64);g=np.asarray(goal,dtype=np.float64)
    for age,episode in enumerate(reversed(episodes)):
        sources=np.asarray(episode['sources'],dtype=np.float64)
        identity=np.eye(actions)[episode['actions']]
        support=np.exp(-4*np.abs(x-sources).sum(-1))[:,None]*identity
        weights=np.exp(-age/32)*support/np.maximum(1,support.sum(0))
        outcome=np.asarray(episode['returns'],dtype=np.float64)@g
        alpha+=weights.T@outcome;beta+=weights.T@(1-outcome);mass+=weights.sum(0)
    return alpha,beta,mass

def projection(events,episode,discount=.95):
    f=np.zeros(2);returns=[]
    for event in reversed(events):
        f=np.asarray(event['feedback'],dtype=float)+discount*f
        returns.append(f.tolist())
    return dict(episode=episode,event_ids=[e['id'] for e in events],sources=[e['source'] for e in events],
                actions=[e['action'] for e in events],returns=list(reversed(returns)))

def router_posterior(profile,trials,heads):
    if not trials:return np.ones(heads),np.ones(heads)
    profiles=np.asarray([t['profile'] for t in trials]);outcomes=np.asarray([t['outcome'] for t in trials])
    identity=np.eye(heads)[[t['head'] for t in trials]]
    ages=np.arange(len(trials)-1,-1,-1)
    w=np.exp(-4*np.abs(np.asarray(profile)-profiles).sum(-1)-ages/32)
    return 1+(w*outcomes)@identity,1+(w*(1-outcomes))@identity
