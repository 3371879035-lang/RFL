"""A trial says what changed, under what conditions; it does not prescribe a rule."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import exp, lgamma, log

from rfl_applicability import sign
from rfl_calibration import distance, width
from rfl_scope_learning import Context, Scoped, past


def unit(counts):
    n=sum(counts)
    return tuple(x/n for x in counts)


def coords(p):
    return (*p.x,*p.lineage)


def counts(rows):
    n=[[0.]*4 for _ in range(4)]
    for f,w in rows:
        n[f.nominal][f.actual]+=w
    return tuple(tuple(r) for r in n)


def evidence(n):
    return sum(sum(lgamma(v+.25)-lgamma(.25) for v in row)-lgamma(sum(row)+1)
               for row in n)


def distribution(real, old):
    return tuple(unit(tuple(.25+d+s for d,s in zip(y,r))) for y,r in zip(real,old))


def expected(nominal, law):
    return sum(p*q*sign(a,b) for b,p in enumerate(nominal) for a,q in enumerate(law[b]))


def entropy(p):
    return -sum(x*log(x) for x in p if x)


@dataclass(frozen=True)
class Cut:
    feature: int
    midpoint: float

    def branch(self,x):
        return int(x[self.feature]>self.midpoint)


@dataclass(frozen=True)
class Explanation:
    cut: Cut | None
    tables: tuple
    log_evidence: float

    def at(self,x):
        return self.tables[self.cut.branch(x) if self.cut else 0]


@dataclass(frozen=True)
class Rivalry:
    alternatives: tuple[Explanation,...]
    weights: tuple

    def decide(self,x,basis,actual_basis=None):
        laws=tuple(h.at(x) for h in self.alternatives)
        values=tuple(expected(basis,p) for p in laws)
        used=sum(w for w,v in zip(self.weights,values) if v>0)
        score=sum(w*v for w,v in zip(self.weights,values))
        if actual_basis is None:
            return score
        unique=tuple(t[actual_basis] for t in laws)
        mean=tuple(sum(w*r[j] for r,w in zip(unique,self.weights)) for j in range(4))
        info=max(0.,entropy(mean)-sum(w*entropy(r) for w,r in zip(self.weights,unique)))
        # Action opposition is evaluated without the unseen baseline ending.
        opposition=2*used*(1-used) if min(values)<=0<max(values) else 0.
        return score,mean,unique[0],info,opposition,values


def could_refute(rows):
    k=defaultdict(set)
    for f in rows:
        k[f.nominal].add(f.actual)
    return {b for b,p in k.items() if len(p)>1}


def fit(receiving,origin=(),allow_split=True):
    received=tuple((f,1.) for f in receiving)
    # Reference cases may advise the kernel, but cannot create a destination cut.
    old=tuple((f,1/max(1,len(origin))) for f in origin)
    seen=counts(received)
    null=Explanation(None,(distribution(seen,counts(old)),),evidence(seen))
    alternatives=[null]
    conflict=could_refute(receiving) if allow_split else set()
    if conflict:
        x=tuple(coords(f.context) for f in receiving)
        for j,col in enumerate(zip(*x)):
            edges=sorted(set(col))
            for a,b in zip(edges,edges[1:]):
                cut=Cut(j,(a+b)/2)
                side=tuple(cut.branch(v) for v in x)
                witnesses=defaultdict(lambda: (set(),set()))
                for (f,_),s in zip(received,side):
                    if f.nominal in conflict:
                        witnesses[f.nominal][s].add(f.actual)
                if not any(l and r and len(l|r)>1 for l,r in witnesses.values()):
                    continue
                rows=tuple(counts((f,w) for (f,w),s in zip(received,side) if s==v) for v in range(2))
                # Every historical fact enters at most its own side, never both slices.
                donor=tuple(counts((f,w) for f,w in old if cut.branch(coords(f.context))==v)
                            for v in range(2))
                alternatives.append(Explanation(cut,tuple(distribution(r,o) for r,o in zip(rows,donor)),
                                                  sum(evidence(r) for r in rows)))
    n=len(alternatives)-1
    # Prior mass 1/2 on unsplit / all split explanations, not 1/2 for every cut.
    logits=tuple(a.log_evidence-(log(n) if i else 0.) for i,a in enumerate(alternatives))
    probs=unit(tuple(exp(v-max(logits)) for v in logits))
    return Rivalry(tuple(alternatives),probs)


@dataclass(frozen=True)
class BaselineVisit:
    root: int
    t: int
    was: int
    x: tuple
    lineage: tuple
    result: int


class Reference:
    def __init__(self,visits,n):
        self.visits=defaultdict(list)
        for v in visits:
            self.visits[v.t,v.was].append(v)
        self.scale={k:width([v.x for v in g]) for k,g in self.visits.items()}
        self.n=n
        self.cache={}

    def read(self,p,exclude=None):
        k=p.key.t,p.key.was
        c=k,p.x,p.lineage,exclude
        if c not in self.cache:
            v=self.visits.get(k,())
            w=self.scale.get(k,())
            ranking=sorted((distance(p.x,r.x,w)+sum(i!=j for i,j in zip(p.lineage,r.lineage)),i,r)
                           for i,r in enumerate(v) if r.root!=exclude)
            mass=[.25]*4
            for d,_,r in ranking[:self.n]:
                mass[r.result]+=1/(1+d)
            self.cache[c]=unit(mass)
        return self.cache[c]


class Head:
    def __init__(self,scope,reference,split):
        self.reference=reference
        self.keys=defaultdict(list)
        old,new=defaultdict(list),defaultdict(list)
        for f in scope.origin:
            old[f.context.key].append(f)
        for f in scope.destination:
            new[f.context.key].append(f)
        self.models={}
        for k in sorted(scope.keys()):
            self.keys[k.t,k.was].append(k)
            self.models[k]=fit(new[k],old[k],split)

    def value(self,p):
        return self.models[p.key].decide(coords(p),self.reference.read(p))

    def question(self,q):
        p=q.context
        rival=self.models.get(p.key)
        if rival is None or len(rival.alternatives)==1:
            return None
        # The paid base ending selects the conditional row to interrogate.
        # It does not enter our pre-action recommendation.
        basis=self.reference.read(p,exclude=q.root)
        value,mean,null,information,opposition,values=rival.decide(coords(p),basis,q.nominal)
        if opposition==0. or information==0.:
            return None
        def leading(mask):
            i=max((i for i,v in enumerate(values) if (v>0)==mask),key=rival.weights.__getitem__)
            alt=rival.alternatives[i]
            return dict(value=values[i],probability=rival.weights[i],cut=asdict(alt.cut) if alt.cut else None,
                        predicted_result=alt.at(coords(p))[q.nominal])
        return dict(information=information,opposition=opposition,value=value,
                    nominal_forecast=basis,expected_actual=mean,pooled_actual=null,
                    pooled_value=values[0],favoring=leading(True),opposing=leading(False),
                    candidate_count=len(rival.alternatives)-1)


@dataclass(frozen=True)
class ConsequenceActor(Scoped):
    head: Head

    def choice(self,t,x,was,prefix):
        lineage=past(self.backbone,prefix)
        v,k=max(((self.head.value(Context(k,x,lineage)),k) for k in self.head.keys.get((t,was),())),
                default=(0.,None))
        return k.try_ if v>0 else was
