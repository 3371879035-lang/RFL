"""A frozen feedback head: induce local residual explanations, then test real actions."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import exp, lgamma, log, log1p

from rfl_practice import Boundary


# Candidate odds relations, not prescribed actions or weights to train.
ODDS = (.125, .25, .5, 1., 2., 4., 8.)
GOALS = (1,2)
ACTIONS = tuple(range(4))


@dataclass(frozen=True)
class Fact:
    root: int
    x: tuple
    action: int
    lost: int


def fact(root,step):
    x=tuple(step["at"]["x"])
    y=(int(step["missed"])+2*int(step["damaged"]))&x[-1]
    return Fact(root,x,step["at"]["action"],y)


def new_facts(raw):
    return (fact(raw["case"],s) for s in raw["trace"] if s["at"]["x"][-1])


def strata(facts):
    groups=defaultdict(list)
    for f in dict.fromkeys(facts):
        for g in GOALS:
            if f.x[-1]&g:
                groups[f.action,g].append((f.root,f.x,int(bool(f.lost&g))))
    return groups


def sumvec(left,right):
    return tuple(a+b for a,b in zip(left,right))


def splits(rows,total):
    # Rows are (physical root, public x, additive statistic).
    for j in range(len(rows[0][1])):
        buckets={}
        for root,x,v in rows:
            before,rs=buckets.get(x[j],((0.,)*len(total),set()))
            rs.add(root)
            buckets[x[j]]=sumvec(before,v),rs
        values=sorted(buckets)
        roots_right=Counter(r for _,rs in buckets.values() for r in rs)
        left=(0.,)*len(total)
        roots_left=set()
        for u,v in zip(values,values[1:]):
            q,rs=buckets[u]
            left=sumvec(left,q)
            roots_left.update(rs)
            for root in rs:
                roots_right[root]-=1
                if not roots_right[root]:
                    del roots_right[root]
            if len(roots_left)>=2 and len(roots_right)>=2:
                yield Boundary(j,u+v),left,tuple(a-b for a,b in zip(total,left))


def beta_evidence(v):
    n,y=v
    return lgamma(y+.5)+lgamma(max(0.,n-y)+.5)-lgamma(n+1)-2*lgamma(.5)


@dataclass(frozen=True)
class Prior:
    probability: float
    cut: Boundary|None=None
    children: tuple=()

    def read(self,x):
        branch=self
        while branch.cut is not None:
            branch=branch.children[branch.cut.branch(x)]
        return branch.probability


def old_tree(rows):
    total=(sum(v[0] for _,_,v in rows),sum(v[1] for _,_,v in rows))
    n,y=total
    p=(y+.5)/(n+1)
    if len(rows)<4 or y==0 or y==n:
        return Prior(p)
    best=max(((beta_evidence(a)+beta_evidence(b),k) for k,a,b in splits(rows,total)),
             default=(float("-inf"),None))
    if best[0]<=beta_evidence(total)+log1p(len(rows[0][1])):
        return Prior(p)
    cut=best[1]
    parts=tuple([v for v in rows if cut.branch(v[1])==j] for j in (0,1))
    return Prior(p,cut,tuple(old_tree(b) for b in parts))


def prior_of(rows):
    priors={}
    for k,t in strata(rows).items():
        root_counts=Counter(r for r,_,_ in t)
        priors[k]=old_tree([(r,x,(1/root_counts[r],y/root_counts[r])) for r,x,y in t])
    return priors


def logmean(v):
    a=max(v)
    return a+log(sum(exp(b-a) for b in v)/len(v))


def likelihood(p,y):
    return tuple(y*log(k)-log1p((k-1)*p) for k in ODDS)


@dataclass(frozen=True)
class Hypothesis:
    action: int
    goal: int
    cut: Boundary|None
    side: int
    weights: tuple
    support: tuple
    relative_evidence: float

    def applies(self,x,a):
        return a==self.action and bool(x[-1]&self.goal) and (
            self.cut is None or self.cut.branch(x)==self.side)

    def predict(self,x,a,p):
        if not self.applies(x,a):
            return p
        return sum(w*k*p/(1-p+k*p) for w,k in zip(self.weights,ODDS))


def hypotheses(priors,facts,scoped):
    global_ideas,local_ideas={},{}
    for (a,g),rows in strata(facts).items():
        if len({r for r,_,_ in rows})<2:
            continue
        denom=Counter(r for r,_,_ in rows)
        prior=priors.get((a,g),Prior(.5))
        values=[(r,x,tuple(v/denom[r] for v in likelihood(prior.read(x),y))) for r,x,y in rows]
        total=tuple(map(sum,zip(*(v for _,_,v in values))))

        def conjecture(key,side,t,score):
            dominant=max(range(len(ODDS)),key=t.__getitem__)
            sums=defaultdict(float)
            for r,x,v in values:
                if key is None or key.branch(x)==side:
                    sums[r]+=v[dominant]
            support=tuple(r for r,q in sums.items() if q>0.)
            if len(support)<2:
                return None
            w=tuple(exp(e-t[dominant]) for e in t)
            return Hypothesis(a,g,key,side,tuple(v/sum(w) for v in w),support,score)

        e0=logmean(total)
        if e0>0.:
            v=conjecture(None,0,total,e0)
            if v:
                global_ideas[a,g]=v
        if scoped:
            best=max(((logmean(t),k,j,t) for k,low,high in splits(values,total)
                      for j,t in enumerate((low,high))),default=None)
            if best and best[0]>max(e0,0.)+log(2.):
                v=conjecture(best[1],best[2],best[3],best[0]-max(0.,e0))
                if v:
                    local_ideas[a,g]=v
    return global_ideas,local_ideas


class Reading:
    def __init__(self,prior,rows,scoped=True):
        self.prior=prior
        self.flat,self.local=hypotheses(prior,rows,scoped)
        self.memo={}

    def read(self,x,a,g):
        k=x,a,g
        if k not in self.memo:
            p=self.prior.get((a,g),Prior(.5)).read(x)
            flat=self.flat.get((a,g))
            local=self.local.get((a,g),flat)
            self.memo[k]=(p,flat.predict(x,a,p) if flat else p,
                          local.predict(x,a,p) if local else p)
        return self.memo[k]


@dataclass(frozen=True)
class Paired:
    x: tuple
    old: Fact
    new: Fact
    endings: tuple

    @property
    def outcome(self):
        u,v=self.endings
        return (v!=u and v&u==u)-(v&u!=u)


@dataclass(frozen=True)
class Move:
    tried: int
    idea: Hypothesis
    helped: tuple
    counts: tuple

    def fits(self,x,a):
        return self.idea.applies(x,a)


def nominate(reading,rows,include_scope):
    theories=dict(reading.flat)
    if include_scope:
        theories.update(reading.local)
    moves=[]
    for (a,g),h in theories.items():
        picks=[]
        for b in ACTIONS:
            used=[r for r in rows if r.new.action==b and h.applies(r.x,r.old.action)]
            wins=sum(r.outcome==1 for r in used)
            losses=sum(r.outcome==-1 for r in used)
            supports=tuple(r.old.root for r in used if r.old.lost&g and not r.new.lost&g
                           and r.endings[1]&g and r.outcome==1)
            if supports and wins>losses:
                picks.append((wins-losses,len(supports),b,supports,(wins,losses,len(used))))
        if picks:
            _,_,b,supports,t=max(picks)
            moves.append(Move(b,h,supports,t))
    return tuple(sorted(moves,key=lambda m:(m.counts[0]-m.counts[1],len(m.helped)),reverse=True))
