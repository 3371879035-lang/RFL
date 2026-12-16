"""Practice assignment, exact proposal verification, and same-count comparisons."""
from collections import defaultdict
import numpy as np

def practice_book(cohort,goals,k,old,proposal,rng):
    groups=defaultdict(list)
    for j in rng.permutation(len(goals)).tolist():
        groups[int(cohort[j]),int(goals[j])].append(j)
    out=[]
    for tag in sorted(groups):
        at=groups[tag]
        for i in range(0,len(at),2):
            ab=at[i:i+2]
            G,V=(ab[0],ab[1]) if len(ab)==2 else ((ab[0],None) if rng.integers(2) else (None,ab[0]))
            alt=None if G is None else int(rng.choice([x for x in range(4) if x not in (k[G],old[G])]))
            comp=None if V is None else int(rng.choice([x for x in range(4) if x!=k[V]]))
            out.append(dict(members=ab,G=G,V=V,alternate=alt,checked=None if V is None else int(proposal[V]),uniform=comp))
    return out

def matching(origin,target,ranks,perm):
    z={a:np.zeros(len(origin),dtype=bool) for a in ('GM','EM')}
    for k in (0,1):
        js=perm[origin[perm]==k]
        n=int(target[js].sum())
        for a in z:
            z[a][js[np.argsort(-ranks[a][js],kind='stable')][:n]]=True
    return z
