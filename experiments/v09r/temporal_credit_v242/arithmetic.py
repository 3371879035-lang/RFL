"""Independent NumPy temporal/scope selection, retaining V241 candidate arithmetic."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('v241_numpy_parent',Path(__file__).resolve().parent.parent/'joint_context_prior_v241'/'arithmetic.py')
previous=importlib.util.module_from_spec(spec); spec.loader.exec_module(previous)
energy=previous.energy
bellman=previous.bellman


def softmax(x,axis=-1):
    e=np.exp(x-x.max(axis=axis,keepdims=True)); return e/e.sum(axis=axis,keepdims=True)


def read(queries,hist,errors,keys,mode,c,ad):
    r=previous.read(queries,hist,errors,keys,'joint_prior_outcome',c,ad)
    if mode!='joint_prior_outcome':
        times=len(ad['time_constants']); scopes=c['observation_dim']+2
        losses=r['losses'].reshape(len(queries),c['actions'],scopes,times)
        if mode=='factor_global':
            g=np.exp(-np.arange(len(hist)-1,-1,-1)/ad['error_time_constant']); g/=g.sum()
            e=np.array(errors['outcome']); e=e-e[:,1:2]
            time_losses=np.broadcast_to(g@e[:,:times],losses.shape[:2]+(times,))
        else: time_losses=losses[:,:,0]
        relative=losses-losses[:,:,:1]
        conditional=softmax(-ad['eta']*relative-np.log(r['counts'].transpose(1,2,0))[...,None],axis=-2)
        temporal=softmax(-ad['eta']*time_losses)
        r['allocation']=(conditional*temporal[...,None,:]).reshape(len(queries),c['actions'],-1)
        r['pooled']=np.einsum('qak,kqan->qan',r['allocation'],r['distribution'][...,1:])
    r['temporal_allocation']=r['allocation'].reshape(len(queries),c['actions'],c['observation_dim']+2,-1).sum(-2)
    return r
