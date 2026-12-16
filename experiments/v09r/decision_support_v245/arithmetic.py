"""Independent NumPy composition and credit arithmetic; stored data only."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('v244_arithmetic_parent',Path(__file__).resolve().parent.parent/'trajectory_credit_v244'/'arithmetic.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
energy=previous.energy;bellman=previous.bellman;softmax=previous.softmax


def scopes(d):
    initial=[tuple([1]*d),tuple([0]*d)]+[tuple(int(i==j) for j in range(d)) for i in range(d)]
    combinations=[tuple((bits>>i)&1 for i in range(d)) for bits in range(2**d)]
    return np.array(initial+[m for m in combinations if m not in initial],float)


def read(queries,hist,errors,keys,mode,c,ad):
    if mode!='combination': return previous.read(queries,hist,errors,keys,mode,c,ad)
    n=len(hist);d=c['observation_dim'];a=c['actions'];f=c['outcomes'];alpha=c['prior_mass'];times=len(ad['time_constants'])
    masks=scopes(d);s=len(masks);k=s*times
    sources=np.array([e['source'] for e in hist]);actions=np.array([e['action'] for e in hist]);identity=np.eye(a)[actions]
    feedback=np.array([e['feedback'] for e in hist]);nxt=np.array([e['next'] for e in hist]);term=np.array([e['terminal'] for e in hist],float)
    distance=np.einsum('qnd,sd->sqn',np.abs(np.asarray(queries)[:,None]-sources[None]),masks)*c['distance_scale']
    age=np.arange(n-1,-1,-1);tau=np.tile(ad['time_constants'],s)
    fresh=np.exp(-age[None,None]/tau[:,None,None]);kernel=np.exp(-np.repeat(distance,times,axis=0))
    local=np.exp(-distance[0])[None]
    direct=local*fresh;residual=(1-local)*kernel*fresh;residual[:times]=0
    dm=direct@identity;rm=residual@identity
    probability=direct[:,:,None]*identity.T[None,None]/(dm+alpha)[...,None]
    probability+=(alpha/(dm+alpha))[...,None]*residual[:,:,None]*identity.T[None,None]/(rm+alpha)[...,None]
    unknown=alpha/(dm+alpha)*alpha/(rm+alpha)
    distribution=np.concatenate((unknown[...,None],probability),-1)
    active=distance[0]>0
    equal=(distance[:,None]==distance[None,:])|(~active)[None,None]
    equal[0,1:]=~active;equal[1:,0]=~active
    counts=(((~equal).astype(float)@identity)==0).sum(0)
    atoms=np.concatenate((feedback/np.sqrt(f),nxt/np.sqrt(d),term[:,None]),1)
    atoms=np.concatenate((np.zeros((1,f+d+1)),atoms))
    means=(distribution@atoms).transpose(1,2,0,3)
    profiles=(means-means[:,:,1:2]).reshape(len(queries),a,-1)
    g=np.exp(-age/ad['error_time_constant'])[None,None]
    pd=np.abs(profiles[:,:,None]-np.asarray(keys)[None,None]).sum(-1)*c['distance_scale']/k
    h=g*np.exp(-pd)*identity.T[None];rem=g-h;b=h+rem/(1+rem.sum(-1,keepdims=True))
    weights=b/b.sum(-1,keepdims=True)
    out=np.asarray(errors['outcome']);losses=weights@(out-out[:,1:2])
    indices,mass,step,path=previous.complete_credits(hist,errors['mean'],c['discount'])
    if len(indices):
        g=(np.exp(-(n-1-indices)/ad['error_time_constant'])*mass)[None,None]
        pd=np.abs(profiles[:,:,None]-np.asarray(keys)[indices][None,None]).sum(-1)*c['distance_scale']/k
        h=g*np.exp(-pd)*identity[indices].T[None];rem=g-h;b=h+rem/(1+rem.sum(-1,keepdims=True));w=b/b.sum(-1,keepdims=True)
        time_losses=w@(path[:,:times]-path[:,1:2])
    else: time_losses=np.zeros(losses.shape[:-1]+(times,))
    relative=losses.reshape(len(queries),a,s,times);relative=relative-relative[:,:,:1]
    conditional=softmax(-ad['eta']*relative-np.log(counts.transpose(1,2,0))[...,None],axis=-2)
    temporal=softmax(-ad['eta']*time_losses)
    allocation=(conditional*temporal[...,None,:]).reshape(len(queries),a,k)
    pooled=np.einsum('qak,kqan->qan',allocation,distribution[...,1:])
    return dict(pooled=pooled,allocation=allocation,losses=losses,counts=counts,distribution=distribution,profiles=profiles,atoms=atoms,temporal_allocation=temporal)
