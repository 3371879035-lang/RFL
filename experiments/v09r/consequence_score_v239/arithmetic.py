"""Separate NumPy implementation for arithmetic comparison, never selects actions."""
import numpy as np


def project(feedback,next_states,terminal,sources,actions,past_feedback,c,tau=32.):
    f=c['outcomes']; a=c['actions']; n=len(sources)
    result=np.zeros((len(feedback),f+a*f+1)); result[:,:f]=feedback/np.sqrt(f); result[:,-1]=terminal
    live=np.asarray(terminal)==0
    if n:
        d=np.abs(np.asarray(next_states)[live,None,:]-np.asarray(sources)[None,:,:]).sum(-1)*c['distance_scale']
        kernel=np.exp(-d-np.arange(n-1,-1,-1)[None,:]/tau)
        identity=np.eye(a)[actions]
        den=kernel@identity+c['prior_mass']
        u=np.einsum('qn,na,nf->qaf',kernel,identity,past_feedback)/den[...,None]
        result[live,f:-1]=u.reshape(np.count_nonzero(live),a*f)/np.sqrt(a*f)
    return result


def energy(p,atoms,actual):
    pair=np.linalg.norm(atoms[:,None]-atoms[None,:],axis=-1)
    first=p@np.linalg.norm(atoms-actual,axis=-1)
    second=((p@pair)*p).sum(-1)
    return first-.5*second,first,second


def read(queries,hist,errors,keys,mode,c,adapt,ref=1):
    n=len(hist); d=c['observation_dim']; a=c['actions']; f=c['outcomes']
    sources=np.array([e['source'] for e in hist]); actions=np.array([e['action'] for e in hist])
    feedback=np.array([e['feedback'] for e in hist]); nxt=np.array([e['next'] for e in hist])
    terminal=np.array([e['terminal'] for e in hist],float); identity=np.eye(a)[actions]
    masks=np.concatenate((np.ones((1,d)),np.zeros((1,d)),np.eye(d)))
    distances=np.einsum('qnd,sd->sqn',np.abs(np.asarray(queries)[:,None]-sources[None]),masks)*c['distance_scale']
    ages=np.arange(n-1,-1,-1); tau=np.tile(adapt['time_constants'],len(masks))
    kernels=np.exp(-np.repeat(distances,len(adapt['time_constants']),axis=0)-ages[None,None]/tau[:,None,None])
    den=kernels@identity+c['prior_mass']
    joint=np.concatenate((feedback/np.sqrt(f),nxt/np.sqrt(d),terminal[:,None]),1)
    joint=np.concatenate((np.zeros((1,joint.shape[1])),joint))
    task=project(feedback,nxt,terminal,sources,actions,feedback,c,adapt['time_constants'][ref%3])
    task=np.concatenate((np.zeros((1,task.shape[1])),task))
    atoms=task if mode in ('task_profile','task_both') else joint
    means=np.einsum('kqn,na,nf->qakf',kernels,identity,atoms[1:])/den.transpose(1,2,0)[...,None]
    profiles=(means-means[:,:,ref:ref+1]).reshape(len(queries),a,-1)
    g=np.exp(-ages/adapt['error_time_constant'])[None,None]
    pd=np.abs(profiles[:,:,None]-np.asarray(keys)[None,None]).sum(-1)*c['distance_scale']/len(tau)
    h=g*np.exp(-pd)*identity.T[None]; rem=g-h
    b=h+rem/(1+rem.sum(-1,keepdims=True)); weights=b/b.sum(-1,keepdims=True)
    kind='outcome' if mode=='outcome_score' else ('task' if mode in ('task_score','task_both') else 'joint')
    er=np.array(errors[kind]); losses=weights@(er-er[:,ref:ref+1])
    counts=np.stack([((distances[:,None]==distances[None,:]) | (actions!=i)[None,None,None,:]).all(-1).sum(0) for i in range(a)],-1)
    logits=-adapt['eta']*losses-np.repeat(np.log(counts),3,axis=0).transpose(1,2,0)
    logits-=logits.max(-1,keepdims=True); allocation=np.exp(logits); allocation/=allocation.sum(-1,keepdims=True)
    pooled=np.einsum('kqn,kqa->qan',kernels,allocation.transpose(2,0,1)/den)*identity.T[None]
    return dict(pooled=pooled,allocation=allocation,losses=losses,counts=counts,kernels=kernels,
                denominator=den,profiles=profiles,task_atoms=task,joint_atoms=joint)
