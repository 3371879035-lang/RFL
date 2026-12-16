"""NumPy completed-episode trajectory credit; no learner or environment execution."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('v243_numpy_parent',Path(__file__).resolve().parent.parent/'mean_temporal_credit_v243'/'arithmetic.py')
previous=importlib.util.module_from_spec(spec); spec.loader.exec_module(previous)
energy=previous.energy; bellman=previous.bellman; softmax=previous.softmax


def complete_credits(hist,mean_errors,discount):
    indices=[]; masses=[]; step=[]; path=[]; start=0
    for end,event in enumerate(hist,1):
        if event['terminal']:
            e=np.asarray(mean_errors[start:end]); length=end-start
            suffix=[]; acc=np.zeros(e.shape[-1]); horizon=0.
            for row in e[::-1]:
                acc=row+discount*acc; horizon=1+discount*horizon; suffix.append(acc/horizon)
            indices.extend(range(start,end)); masses.extend([1/length]*length)
            step.extend(e); path.extend(suffix[::-1]); start=end
    return np.array(indices,int),np.array(masses),np.array(step),np.array(path)


def read(queries,hist,errors,keys,mode,c,ad):
    if mode in ('joint_prior_outcome','mean_profile'):
        return previous.read(queries,hist,errors,keys,mode,c,ad)
    r=previous.read(queries,hist,errors,keys,'mean_profile',c,ad)
    indices,mass,step,path=complete_credits(hist,errors['mean'],c['discount'])
    times=len(ad['time_constants']); scopes=c['observation_dim']+2; experts=times*scopes
    if len(indices):
        actions=np.array([hist[i]['action'] for i in indices]); identity=np.eye(c['actions'])[actions]
        g=(np.exp(-(len(hist)-1-indices)/ad['error_time_constant'])*mass)[None,None]
        distance=np.abs(r['profiles'][:,:,None]-np.asarray(keys)[indices][None,None]).sum(-1)*c['distance_scale']/experts
        h=g*np.exp(-distance)*identity.T[None]; remainder=g-h
        b=h+remainder/(1+remainder.sum(-1,keepdims=True)); weights=b/b.sum(-1,keepdims=True)
        credit=path if mode=='episode_path' else step
        time_losses=weights@(credit[:,:times]-credit[:,1:2])
    else: time_losses=np.zeros(r['losses'].shape[:-1]+(times,))
    losses=r['losses'].reshape(len(queries),c['actions'],scopes,times)
    conditional=softmax(-ad['eta']*(losses-losses[:,:,:1])-np.log(r['counts'].transpose(1,2,0))[...,None],axis=-2)
    temporal=softmax(-ad['eta']*time_losses)
    r['allocation']=(conditional*temporal[...,None,:]).reshape(len(queries),c['actions'],-1)
    r['pooled']=np.einsum('qak,kqan->qan',r['allocation'],r['distribution'][...,1:])
    r['temporal_allocation']=temporal
    return r
