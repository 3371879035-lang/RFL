"""Read complete and single-program event facts without manufacturing missing outcomes."""
from dataclasses import dataclass
from random import Random

import numpy as np

from rfl_recurrence import subset_value
from rfl_whole_program_choice_v311 import Choice

MODES=("pairs","no_success","all")
DIFFERENCE=np.array([[subset_value(a,b) for b in range(4)] for a in range(4)],dtype=float)


@dataclass(frozen=True)
class Fact:
    root: int
    frame: tuple
    outcomes: tuple

    @property
    def complete(self):
        return None not in self.outcomes


def atomic(raw,n):
    f=raw["fork"]
    if f is None:
        return None
    labels=[None]*n
    labels[f["member"]]=raw["result"]
    return Fact(raw["case"],tuple(f["view"]),tuple(labels))


def enter(ledger,fact):
    p=ledger.get(fact.root)
    if p is not None:
        assert p.frame==fact.frame and len(p.outcomes)==len(fact.outcomes)
        assert all(x is None or x==y for x,y in zip(p.outcomes,fact.outcomes))
    ledger[fact.root]=fact


def observations(rows,n,mode):
    out=np.zeros((len(rows),n-1,24),dtype=float)
    partial=success=complete=0
    for i,q in enumerate(rows):
        done=q.complete
        if not done and (mode=="pairs" or mode=="no_success" and 3 in q.outcomes):
            continue
        x=q.outcomes[0]
        complete+=done
        partial+=not done
        success+=not done and 3 in q.outcomes
        for j,y in enumerate(q.outcomes[1:]):
            if x is not None and y is not None:
                out[i,j,4*x+y]=1.
            elif x is not None:
                out[i,j,16+x]=1.
            elif y is not None:
                out[i,j,20+y]=1.
    return out,(complete,partial,success)


def tables(counts,sweeps):
    """Regularized observed-data likelihood; never emit a guessed factual record."""
    joint=counts[..., :16].reshape((*counts.shape[:-1],4,4))+1./16.
    first=counts[...,16:20,None]
    second=counts[...,None,20:24]
    p=joint/joint.sum(axis=(-1,-2),keepdims=True)
    for _ in range(sweeps):
        mass=joint+first*p/p.sum(axis=-1,keepdims=True)+second*p/p.sum(axis=-2,keepdims=True)
        p=mass/mass.sum(axis=(-1,-2),keepdims=True)
    return p


def predictive(p):
    return np.concatenate((p.reshape((*p.shape[:-2],16)),p.sum(axis=-1),p.sum(axis=-2)),axis=-1)


def choose(p):
    ev=(p*DIFFERENCE).sum(axis=(-1,-2))
    return np.argmax(np.concatenate((np.zeros((*ev.shape[:-1],1)),ev),axis=-1),axis=-1)


class FrameDesign:
    def __init__(self,rows,n,folds,sweeps):
        self.rows=tuple(rows)
        self.n=n
        self.folds=folds
        self.sweeps=sweeps
        self.cuts=[]
        left=[np.ones(len(rows),dtype=np.bool_)]
        tested={left[0].tobytes(),np.zeros(len(rows),dtype=np.bool_).tobytes()}
        if rows:
            arr=np.array([r.frame for r in rows],dtype=np.int64)
            for k,x in enumerate(arr.T):
                u=np.unique(x)
                for a,b in zip(u,u[1:]):
                    p=2*x<=a+b
                    key=p.tobytes()
                    if key not in tested:
                        tested.add(key)
                        tested.add((~p).tobytes())
                        self.cuts.append((k,int(a+b)))
                        left.append(p)
        masks=np.stack(left)
        self.regions=np.stack((masks,~masks),axis=1).reshape((2*len(left),len(rows))).astype(float)
        self.fold=np.array([Random(r.root).randrange(folds) for r in rows],dtype=np.int64)

    def read(self,mode):
        obs,info=observations(self.rows,self.n,mode)
        if not len(self.rows):
            return Choice(0),dict(complete=0,partial=0,success=0,cuts=0,cv_global=0.,cv_chosen=0.)
        weighted=obs/np.maximum(1.,obs.sum(axis=(1,2),keepdims=True))
        flat=obs.reshape(len(self.rows),-1)
        val=weighted.reshape(len(self.rows),-1)

        def suff(r,selected):
            return (self.regions[:,selected]@r[selected]).reshape((-1,2,self.n-1,24))

        score=np.zeros(1+len(self.cuts))
        for k in range(self.folds):
            held=self.fold==k
            if not any(held):
                continue
            theta=tables(suff(flat,~held),self.sweeps)
            score+=(np.log(predictive(theta))*suff(val,held)).sum(axis=(1,2,3))
        post=tables(suff(flat,np.ones(len(self.rows),dtype=bool)),self.sweeps)
        picks=choose(post)
        prior=int(picks[0,0])
        selected=max((k for k in range(1,len(picks)) if picks[k,0]!=picks[k,1] and score[k]>score[0]),
                     key=lambda k:(score[k],-k),default=0)
        if selected:
            j,bd=self.cuts[selected-1]
            q=Choice(prior,j,bd,int(picks[selected,0]),int(picks[selected,1]))
        else:
            q=Choice(prior)
        return q,dict(complete=info[0],partial=info[1],success=info[2],cuts=len(self.cuts),
                      cv_global=float(score[0]),cv_chosen=float(score[selected]))


def readouts(ledger,n,contract,modes=MODES):
    design=FrameDesign(tuple(ledger.values()),n,contract["folds"],contract["map_sweeps"])
    choices={}
    score={}
    for m in modes:
        choices[m],score[m]=design.read(m)
    return choices,score
