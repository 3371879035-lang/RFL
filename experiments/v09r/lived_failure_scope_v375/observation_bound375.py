"""Identical inputs with conflicting real intervention signs: a finite-sample decision bound, not irreducible population noise."""
from read375 import *
def groups(X,dt,root):
    labels,inverse=np.unique(X,axis=0,return_inverse=True);ii=inverse.ravel()
    ct=np.zeros((len(labels),3),int);np.add.at(ct,(ii,dt+1),1)
    hard=np.minimum(ct[:,0],ct[:,2]);amb=(hard>0);size=ct.sum(1)
    a=dict(opportunities=len(dt),exact_signatures=len(ct),repeated_signatures=int((size>1).sum()),rows_in_repeated=int(size[size>1].sum()),opposite_signatures=int(amb.sum()),rows_in_opposite=int(size[amb].sum()),minimum_direction_errors=int(hard.sum()),per_instance_best=int(ct[:,2].sum()),best_same_input=int(np.maximum(0,ct[:,2]-ct[:,0]).sum()))
    assert a['per_instance_best']-a['best_same_input']==a['minimum_direction_errors']
    witness=None
    if amb.any():
        b=int(np.argmax(hard));j=int(np.flatnonzero((ii==b)&(dt>0))[0]);l=int(np.flatnonzero((ii==b)&(dt<0))[0]);witness=dict(roots=[int(root[j]),int(root[l])],signed=[1,-1],within_signature=ct[b].tolist())
    return a,witness
def main():
    assert rd(R/'exit.json')['complete'];out=defaultdict(Counter);src={};examples=[]
    for i in C['sources']:
        collect=defaultdict(list)
        for j in range(C['blind_panels']):
            d=R/str(i)/f'{j:03}_blind';p=nz(d/'before.npz');a=nz(d/'actions.npz');y=nz(d/'raw.npz')['y']
            for k in K:
                b=a[k+'_loc'];xf=np.c_[a[k+'_X'],a[k+'_prior'],b,p[k+'_loc_q'],p['goal'],p['offer']]
                # Larger signature is audit-only: raw visible opening/arrival traces were not given as an extra query-free input.
                richer=np.c_[xf,p['op'],p['arr']]
                collect[k].append((xf,richer,(1-2*b.astype(int))*y,p['root']))
        for k in K:
            X,large,dt,rt=[np.concatenate(v) for v in zip(*collect[k])]
            for name,V in [('policy_plus_offer',X),('also_archived_opening_arrival',large)]:
                a,e=groups(V,dt,rt);out[k+'/'+name].update(a);src[f'{i}/{k}/{name}']=a
                if e:examples.append(dict(source=i,k=k,signature=name,**e))
    save(R/'report/observation_bound.json',dict(note='Groups exact finite input tuples within lineage/history across four held panels, no rounding or pooled sources. Offer included even if richer than fitted head. Optimistic hindsight bound on these samples only; not a new fitted policy. A zero lower bound does not imply learnability or determinism.',counts=out,sources=src,examples=examples))
if __name__=='__main__':main()
