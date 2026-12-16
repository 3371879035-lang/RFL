"""Separate NumPy equations for real-transition goal-projected validation."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('v244_value_arithmetic',Path(__file__).resolve().parent.parent/'trajectory_credit_v244/arithmetic.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
softmax=previous.softmax;energy=previous.energy


def read(queries,hist,errors,keys,mode,c,ad,goal=None):
    if mode=='episode_path':return previous.read(queries,hist,errors,keys,mode,c,ad)
    r=previous.read(queries,hist,errors,keys,'episode_path',c,ad)
    n=len(hist);a=c['actions'];times=len(ad['time_constants']);scopes=c['observation_dim']+2;k=times*scopes
    identity=np.eye(a)[[e['action'] for e in hist]]
    ages=np.arange(n-1,-1,-1);g=np.exp(-ages/ad['error_time_constant'])[None,None]
    pd=np.abs(r['profiles'][:,:,None]-np.asarray(keys)[None,None]).sum(-1)*c['distance_scale']/k
    h=g*np.exp(-pd)*identity.T[None];rem=g-h;b=h+rem/(1+rem.sum(-1,keepdims=True));weights=b/b.sum(-1,keepdims=True)
    same=np.all(np.array(errors['goals'])==np.array(goal),axis=-1)
    if np.any(same):
        w=weights[...,same];w=w/w.sum(-1,keepdims=True)
        es=np.array(errors['value'])[same];loss=w@(es-es[:,1:2])
    else:loss=np.zeros((len(queries),a,k))
    relative=loss.reshape(len(queries),a,scopes,times);relative=relative-relative[:,:,:1]
    cond=softmax(-ad['eta']*relative-np.log(r['counts'].transpose(1,2,0))[...,None],axis=-2)
    r['losses']=loss;r['allocation']=(cond*r['temporal_allocation'][...,None,:]).reshape(len(queries),a,k)
    r['pooled']=np.einsum('qak,kqan->qan',r['allocation'],r['distribution'][...,1:])
    return r


def plan(readout,hist,goal,c,mode):
    reward=np.array([e['feedback'] for e in hist])@np.array(goal)
    live=np.array([i for i,e in enumerate(hist) if not e['terminal']],int)
    values=reward.copy();critic=np.zeros_like(reward)
    for _ in range(c['depth']-1):
        critic=values.copy();values=reward.copy()
        values[live]+=c['discount']*(readout['pooled'][1:1+len(live)]@critic).max(-1)
    q=readout['pooled'][0]@values
    forecast=readout['distribution'][:,0,:,1:]@(reward if mode=='goal_now' else values)
    return q,forecast,critic


def observed_target(readout,critic,event,goal,c,mode):
    immediate=float(np.dot(event['feedback'],goal))
    continuation=0. if mode=='goal_now' or event['terminal'] else float((readout['pooled'][-1]@critic).max())
    return immediate+c['discount']*continuation,immediate,continuation
