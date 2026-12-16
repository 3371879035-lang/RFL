"""Independent NumPy arithmetic for the joint-context empirical prior."""
import numpy as np


def energy(p,atoms,y):
    pair=np.linalg.norm(atoms[:,None]-atoms[None,:],axis=-1)
    first=p@np.linalg.norm(atoms-y,axis=-1)
    second=((p@pair)*p).sum(-1)
    return first-.5*second,first,second


def read(queries,hist,errors,keys,mode,c,ad):
    n=len(hist); d=c['observation_dim']; a=c['actions']; f=c['outcomes']; alpha=c['prior_mass']
    sources=np.array([e['source'] for e in hist]); actions=np.array([e['action'] for e in hist])
    feedback=np.array([e['feedback'] for e in hist]); nxt=np.array([e['next'] for e in hist]); terminal=np.array([e['terminal'] for e in hist],float)
    identity=np.eye(a)[actions]; masks=np.concatenate((np.ones((1,d)),np.zeros((1,d)),np.eye(d)))
    distances=np.einsum('qnd,sd->sqn',np.abs(np.asarray(queries)[:,None]-sources[None]),masks)*c['distance_scale']
    ages=np.arange(n-1,-1,-1); tau=np.tile(ad['time_constants'],len(masks))
    freshness=np.exp(-ages[None,None]/tau[:,None,None]); scope=np.exp(-np.repeat(distances,3,axis=0))
    if mode in ('flat_joint','flat_outcome','full_outcome'):
        kernel=scope*freshness; den=kernel@identity+alpha
        probability=kernel[:,:,None]*identity.T[None,None]/den[...,None]
        unknown=alpha/den
        equal=distances[:,None]==distances[None,:]
    else:
        local=np.exp(-distances[0])[None]
        direct=local*freshness; remainder=(1-local)*scope*freshness
        remainder[:3]=0
        dm=direct@identity; rm=remainder@identity
        probability=(direct[:,:,None]*identity.T[None,None]/(dm+alpha)[...,None]
            +(alpha/(dm+alpha))[...,None]*remainder[:,:,None]*identity.T[None,None]/(rm+alpha)[...,None])
        unknown=alpha/(dm+alpha)*alpha/(rm+alpha)
        active=distances[0]>0
        equal=(distances[:,None]==distances[None,:]) | (~active)[None,None]
        equal[0,1:]=~active; equal[1:,0]=~active
    distribution=np.concatenate((unknown[...,None],probability),-1)
    counts=(((~equal).astype(float)@identity)==0).sum(0)
    atoms=np.concatenate((feedback/np.sqrt(f),nxt/np.sqrt(d),terminal[:,None]),1)
    atoms=np.concatenate((np.zeros((1,atoms.shape[1])),atoms))
    means=(distribution@atoms).transpose(1,2,0,3)
    profiles=(means-means[:,:,1:2]).reshape(len(queries),a,-1)
    g=np.exp(-ages/ad['error_time_constant'])[None,None]
    pd=np.abs(profiles[:,:,None]-np.asarray(keys)[None,None]).sum(-1)*c['distance_scale']/len(tau)
    h=g*np.exp(-pd)*identity.T[None]; rem=g-h
    b=h+rem/(1+rem.sum(-1,keepdims=True)); weights=b/b.sum(-1,keepdims=True)
    kind='joint' if mode in ('flat_joint','joint_prior_joint') else 'outcome'
    er=np.asarray(errors[kind]); losses=weights@(er-er[:,1:2])
    logits=-ad['eta']*losses-np.repeat(np.log(counts),3,axis=0).transpose(1,2,0)
    if mode=='full_outcome': logits[:,:,3:]=-np.inf
    logits-=logits.max(-1,keepdims=True); allocation=np.exp(logits); allocation/=allocation.sum(-1,keepdims=True)
    pooled=np.einsum('qak,kqan->qan',allocation,distribution[...,1:])
    return dict(pooled=pooled,allocation=allocation,losses=losses,counts=counts,distribution=distribution,
                profiles=profiles,atoms=atoms)


def bellman(readout,hist,goal,c):
    reward=np.array([e['feedback'] for e in hist])@goal
    live=np.array([i for i,e in enumerate(hist) if not e['terminal']],int)
    values=reward.copy()
    for _ in range(c['depth']-1):
        updated=reward.copy(); updated[live]=reward[live]+c['discount']*(readout['pooled'][1:]@values).max(-1)
        values=updated
    return readout['pooled'][0]@values
