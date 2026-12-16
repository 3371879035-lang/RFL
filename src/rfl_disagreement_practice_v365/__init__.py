"""Choose a physical trial using the public action disagreement of complete policies."""
import numpy as np

def slates(eligible, acts, n, rng):
    movable = (acts != acts[:, :1]).any(1)
    order = rng.permutation(np.flatnonzero(eligible))
    assert len(order) >= n and not np.any(movable & ~eligible)
    d, u = order[movable[order]], order[~movable[order]]
    boxes = [list(d[j::n]) for j in range(n)]
    for j, i in enumerate(u):
        boxes[(len(d)+j) % n].append(i)
    return [rng.permutation(v).astype(int) for v in boxes]

def representatives(acts):
    _, first = np.unique(np.packbits(acts.T,axis=1,bitorder='little'),axis=0,return_index=True)
    return np.sort(first)

def probabilities(method, a, rep, scores, t, scale, floor=.25, eta=.7):
    dis=(a != a[:, :1]).any(1)
    if method=='random' or not dis.any():return np.full(len(a),1./len(a))
    equal=dis.astype(float)/dis.sum()
    if method=='dispute':return equal
    if method not in ('static','active'):raise ValueError(method)
    w=np.ones(len(rep))
    if method=='active':
        z=scores[rep]*eta/(scale*np.sqrt(1.+t));w=np.exp(z-z.max())
    # Compute both sides independently: do not subtract a tiny split from one.
    aa=a[:,rep];left=aa@w;right=(~aa)@w
    split=left*right
    return (1.-floor)*split/split.sum()+floor*equal if split.sum()>0 else equal

def draw(q, coin):
    c=np.cumsum(q);c[-1]=1.
    return int(np.searchsorted(c,coin,side='right'))

def update(scores,actions,u,q):
    scores+=(actions.astype(int)-int(actions[0]))*u/q

def whole(scores,size):
    tied=np.flatnonzero(np.isclose(scores,scores.max(),rtol=0,atol=1e-10))
    return int(tied[np.argmin(np.asarray(size)[tied])])
