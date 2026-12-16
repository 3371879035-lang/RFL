"""Effect prediction from paired memory. No simulator, labels, or scores imported."""
from collections import Counter
from itertools import combinations
from math import log
import numpy as np

ATOMS = (
    "visible threat distance", "walk landing threat distance", "flash landing threat distance",
    "flash span", "walk landing exits", "flash landing exits",
    "walk landing visible treasure distance", "flash landing visible treasure distance",
    "current exits", "visible treasure count",
)
SCALES = np.array([20,21,21,10,9,9,21,21,8,10.],dtype=float)
TERM = tuple((i,-1) for i in range(len(ATOMS))) + tuple(
    p for group in ((0,1,2),(4,5,8),(6,7)) for p in combinations(group,2)
)

def value(obs, i, j):
    return obs["atoms"][i] - (obs["atoms"][j] if j >= 0 else 0)

def key(r, obs):
    return (obs["x"], *(int(2*value(obs,i,j)<=t) for i,j,t in r))

def delta(a,b):
    return [int(q)-int(p) for p,q in zip(a["req"],b["req"])]

def label(ds):
    return 0 if -1 in ds else 2 if 1 in ds else 1

def act(p):
    return int(p[2]>p[0])

def counts(dataset, representation):
    total=np.zeros(3,int)
    cells={}
    for e in dataset:
        k=key(representation,e["obs"])
        n=cells.setdefault(k,np.zeros(3,int))
        n[e["label"]]+=1;total[e["label"]]+=1
    return total,cells

def smooth(local, outside):
    q=(outside+1.)/(outside.sum()+3.)
    return (local+2*q)/(local.sum()+2)

class Predictor:
    def __init__(self,data,representation=(),rich=False):
        self.rep=tuple(map(tuple,representation));self.rich=rich
        self.total,self.cells=counts(data,self.rep)
        self.empty=np.zeros(3,int)
        if rich:
            self.X=np.asarray([e["obs"]["atoms"] for e in data])/SCALES
            self.B=np.array([e["obs"]["x"] for e in data],int)
            self.Y=np.array([e["label"] for e in data],int)
            self.hamm=np.array([x.bit_count()/5 for x in range(32)])
    def at(self,obs):
        if self.rich:
            diff=np.abs(self.X-obs["atoms"]/SCALES).mean(1)+self.hamm[self.B^obs["x"]]
            local=np.bincount(self.Y[diff.argsort(kind="stable")[:8]],minlength=3)
        else:
            local=self.cells.get(key(self.rep,obs),self.empty)
        return smooth(local,self.total-local).tolist()

def loo(dataset,rep):
    t,c=counts(dataset,rep)
    terms=0.
    for k,n in c.items():
        outside=t-n
        q=(outside+1.)/(outside.sum()+3.)
        nn=n.sum()+1.
        terms+=sum(int(v)*log((v-1+2*q[y])/nn) for y,v in enumerate(n) if v)
    return terms

def proposals(dataset,current):
    # Present only if the same existing view actually predicts opposite practical needs.
    kept={k:{0:[],2:[]} for k in set(key(current,e["obs"]) for e in dataset)}
    for e in dataset:
        if e["label"] in (0,2):kept[key(current,e["obs"])][e["label"]].append(e)
    found={};pairs=0
    for z in kept.values():
        for low in z[0]:
            for high in z[2]:
                pairs+=1
                for i,j in TERM:
                    a=value(low["obs"],i,j);b=value(high["obs"],i,j)
                    tag=(i,j,a+b)
                    if a!=b and tag not in current:
                        found.setdefault(tag,[low["id"],high["id"]])
    return found,pairs

def nominate(dataset,current):
    options,collisions=proposals(dataset,current)
    if not options:return dict(witnesses=collisions,candidates=0,trial=None,reference_loo=loo(dataset,current))
    base=loo(dataset,current)
    trial=max(sorted(options),key=lambda v:loo(dataset,(*current,v)))
    ll=loo(dataset,(*current,trial))
    return dict(witnesses=collisions,candidates=len(options),trial=trial,
                source=options[trial],trial_loo=ll,reference_loo=base)

def phase(data,available,public,execute,priority):
    """Two waves: matching actual effect trials shared by competing evidence readouts."""
    tied={i:n for n,i in enumerate(priority)}
    selected=();retro=();waves=[]
    for wave in range(2):
        ref=Predictor(data,selected)
        nom=nominate(data,selected)
        rnom=nominate(data,retro)
        p=nom["trial"];r=rnom["trial"]
        trial=(*selected,p) if p is not None else selected
        alternative=Predictor(data,trial)
        views=Counter(e["obs"]["x"] for e in data)
        scores={}
        for i in available:
            o=public[i];p0=ref.at(o);p1=alternative.at(o)
            dist=sum(abs(a-b) for a,b in zip(p0,p1))/2
            scores[i]=(act(p0)!=act(p1),dist,-views[o["x"]],-tied[i],p0,p1)
        order=sorted(available,key=lambda i:scores[i][:4],reverse=True)[:8]
        earned=0.
        observed=[]
        for i in order:
            pair=execute(i)
            d,dp,p0,p1=scores[i][0],scores[i][1],scores[i][4],scores[i][5]
            yy=pair["label"]
            earned+=log(p1[yy])-log(p0[yy])
            pair.update(p_ref=p0,p_new=p1,action_disagreement=d,tv=dp)
            observed.append(pair)
        approve=p is not None and earned>0
        after=trial if approve else selected
        retro_after=(*retro,r) if r is not None and rnom["trial_loo"]>rnom["reference_loo"] else retro
        waves.append(dict(wave=wave,reference=selected,prospective_nomination=nom,
                          candidate=trial,after=after,adopted=approve,log_gain=earned,
                          retro_reference=retro,retro_nomination=rnom,retro_after=retro_after,
                          outcomes=observed))
        selected=after;retro=retro_after
        data.extend(observed)
        available=[i for i in available if i not in order]
    return selected,retro,waves
