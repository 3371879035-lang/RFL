"""NumPy form of the two Bellman responsibilities."""
import numpy as np


def energy(p,atoms,y):
    pair=np.linalg.norm(atoms[:,None]-atoms[None,:],axis=-1)
    first=p@np.linalg.norm(atoms-y,axis=-1)
    second=((p@pair)*p).sum(-1)
    return first-.5*second,first,second


def read(queries,hist,errors,keys,mode,c,ad):
    n=len(hist); d=c['observation_dim']; a=c['actions']; f=c['outcomes']; ref=1
    sources=np.array([e['source'] for e in hist]); actions=np.array([e['action'] for e in hist])
    feedback=np.array([e['feedback'] for e in hist]); nxt=np.array([e['next'] for e in hist]); term=np.array([e['terminal'] for e in hist],float)
    identity=np.eye(a)[actions]; masks=np.concatenate((np.ones((1,d)),np.zeros((1,d)),np.eye(d)))
    distances=np.einsum('qnd,sd->sqn',np.abs(np.asarray(queries)[:,None]-sources[None]),masks)*c['distance_scale']
    ages=np.arange(n-1,-1,-1); tau=np.tile(ad['time_constants'],len(masks))
    kernels=np.exp(-np.repeat(distances,3,axis=0)-ages[None,None]/tau[:,None,None])
    den=kernels@identity+c['prior_mass']
    joint=np.concatenate((feedback/np.sqrt(f),nxt/np.sqrt(d),term[:,None]),1)
    joint=np.concatenate((np.zeros((1,joint.shape[1])),joint))
    means=np.einsum('kqn,na,nf->qakf',kernels,identity,joint[1:])/den.transpose(1,2,0)[...,None]
    profiles=(means-means[:,:,ref:ref+1]).reshape(len(queries),a,-1)
    g=np.exp(-ages/ad['error_time_constant'])[None,None]
    pd=np.abs(profiles[:,:,None]-np.asarray(keys)[None,None]).sum(-1)*c['distance_scale']/len(tau)
    h=g*np.exp(-pd)*identity.T[None]; rem=g-h
    b=h+rem/(1+rem.sum(-1,keepdims=True)); weights=b/b.sum(-1,keepdims=True)
    counts=np.stack([((distances[:,None]==distances[None,:]) | (actions!=i)[None,None,None,:]).all(-1).sum(0) for i in range(a)],-1)
    divisor=np.repeat(np.log(counts),3,axis=0).transpose(1,2,0)
    pools=[]; allocations=[]; losses=[]
    kinds=('joint' if mode=='shared_joint' else 'outcome','continuation' if mode=='split_live' else 'joint')
    for kind in kinds:
        e=np.array(errors[kind]); loss=weights@(e-e[:,ref:ref+1])
        logits=-ad['eta']*loss-divisor; logits-=logits.max(-1,keepdims=True)
        allocation=np.exp(logits); allocation/=allocation.sum(-1,keepdims=True)
        pool=np.einsum('kqn,kqa->qan',kernels,allocation.transpose(2,0,1)/den)*identity.T[None]
        pools.append(pool); allocations.append(allocation); losses.append(loss)
    return dict(pools=pools,allocations=allocations,losses=losses,counts=counts,kernels=kernels,
                denominator=den,profiles=profiles,joint_atoms=joint)


def bellman(readout,hist,goal,c):
    reward=np.array([e['feedback'] for e in hist])@goal
    live=np.array([i for i,e in enumerate(hist) if not e['terminal']],int)
    immediate=readout['pools'][0]@reward; q=immediate
    for _ in range(c['depth']-1):
        future=np.zeros(len(hist)); future[live]=q[1:].max(-1)
        q=immediate+c['discount']*(readout['pools'][1]@future)
    return q
