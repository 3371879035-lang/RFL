"""Separate NumPy reconstruction of mean temporal credit."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('v242_numpy_parent',Path(__file__).resolve().parent.parent/'temporal_credit_v242'/'arithmetic.py')
previous=importlib.util.module_from_spec(spec); spec.loader.exec_module(previous)
energy=previous.energy; bellman=previous.bellman; softmax=previous.softmax


def read(queries,hist,errors,keys,mode,c,ad):
    if mode!='mean_profile': return previous.read(queries,hist,errors,keys,mode,c,ad)
    r=previous.read(queries,hist,errors,keys,'factor_profile',c,ad)
    n=len(hist); times=len(ad['time_constants']); scopes=c['observation_dim']+2; experts=times*scopes
    actions=np.array([e['action'] for e in hist]); identity=np.eye(c['actions'])[actions]
    ages=np.arange(n-1,-1,-1); g=np.exp(-ages/ad['error_time_constant'])[None,None]
    pd=np.abs(r['profiles'][:,:,None]-np.asarray(keys)[None,None]).sum(-1)*c['distance_scale']/experts
    h=g*np.exp(-pd)*identity.T[None]; remainder=g-h
    b=h+remainder/(1+remainder.sum(-1,keepdims=True)); weights=b/b.sum(-1,keepdims=True)
    mean=np.asarray(errors['mean']); time_losses=weights@(mean[:,:times]-mean[:,1:2])
    losses=r['losses'].reshape(len(queries),c['actions'],scopes,times)
    conditional=softmax(-ad['eta']*(losses-losses[:,:,:1])-np.log(r['counts'].transpose(1,2,0))[...,None],axis=-2)
    temporal=softmax(-ad['eta']*time_losses)
    r['allocation']=(conditional*temporal[...,None,:]).reshape(len(queries),c['actions'],-1)
    r['pooled']=np.einsum('qak,kqan->qan',r['allocation'],r['distribution'][...,1:])
    r['temporal_allocation']=temporal
    return r
