"""Sparse real practice. A question is not a label, and an unknown suffix is not a zero."""
from collections import defaultdict
from dataclasses import dataclass

from rfl_applicability import sign
from rfl_calibration import distance,width
from rfl_live_response import Intent,Opening


@dataclass(frozen=True)
class First:
    root: int
    where: Opening
    ordinary: int
    ending: int
    response: object = None


@dataclass(frozen=True)
class Second:
    root: int
    response: object
    action: int
    previous: int
    ending: int


@dataclass(frozen=True)
class Question:
    root: int
    opening: Opening
    first: int
    second: int | None


@dataclass(frozen=True)
class Estimate:
    votes: tuple = (0.,0.,0.)
    endings: tuple = (0.,0.,0.,0.)
    unknown: float = 0.
    roots: tuple = ()

    @property
    def net(self):
        return self.votes[2]-self.votes[0]

    @property
    def mass(self):
        return sum(self.votes)

    @property
    def mean(self):
        return self.net/(1+self.mass)

    @property
    def bounds(self):
        n=1+self.mass+self.unknown
        return ((self.net-self.unknown)/n,(self.net+self.unknown)/n)

    def after(self,z):
        return (self.net+z)/(2+self.mass)

    def possible(self):
        # An entire predictive distribution of endings; never written to experience.
        t=1+sum(self.endings)
        return tuple((n+.25)/t for n in self.endings)


def observations(near):
    evidence=[0.]*3
    labels=[0.]*4
    roots=[]
    unknown=0.
    for d,root,earlier,actual in near:
        w=1/(1+d)
        if actual is None:
            unknown+=w
        else:
            evidence[1+sign(actual,earlier)]+=w
            labels[actual]+=w
            roots.append(root)
    return Estimate(tuple(evidence),tuple(labels),unknown,tuple(roots))


class SparsePractice:
    def __init__(self,first,tail,n):
        self.first=tuple(first)
        self.second=tuple(tail)
        self.n=n
        self.given=defaultdict(list)
        self.suffix=defaultdict(list)
        self.a={ (v.root,v.where.tried):v for v in self.first }
        self.b={ (v.root,v.response.first.tried,v.action):v for v in self.second }
        for v in self.first:
            self.given[v.where.tried].append(v)
        for v in self.second:
            self.suffix[v.response.first.tried,v.action].append(v)
        use=[v.response for v in self.first if v.response is not None]
        self.scales=(width([v.where.x for v in self.first]),width([r.current for r in use]),
                     width([r.measured for r in use]))
        self.cache={}
        self._projection={}
        self._tail_cache={}

    def initial_distance(self,o,p):
        return (o.was!=p.was)+distance(o.x,p.x,self.scales[0])/len(o.x)

    def initial_near(self,o,a,exclude):
        cases=self.given.get(a,())
        return sorted((self.initial_distance(o,v.where),idx,v)
                      for idx,v in enumerate(cases) if v.root!=exclude)[:self.n]

    def terminal_near(self,r,a,exclude=None):
        k=r,a,exclude
        if k not in self._tail_cache:
            frame=lambda f:(self.initial_distance(r.first,f.first)
                             +distance(r.current,f.current,self.scales[1])/len(r.current)
                             +distance(r.measured,f.measured,self.scales[2])/len(r.measured)
                             +(r.base_action!=f.base_action))
            uses=self.suffix.get((r.first.tried,a),())
            near=sorted((frame(v.response),j,v) for j,v in enumerate(uses) if v.root!=exclude)[:self.n]
            self._tail_cache[k]=observations((d,v.root,v.previous,v.ending) for d,_,v in near)
        return self._tail_cache[k]

    def tail(self,kind,first,where=None,exclude=None):
        reads=tuple(self.terminal_near(where,a,exclude) for a in range(4))
        values=tuple(r.mean if a!=where.base_action else 0. for a,r in enumerate(reads))
        best,a=max((v,a) for a,v in enumerate(values) if a!=where.base_action)
        return Intent(a if best>0. else None,values,reads[a].roots if best>0. else ())

    def project(self,first):
        k=first.root,first.where.tried
        if k not in self._projection:
            r=first.response
            if r is None:
                a,y=None,first.ending
            else:
                a=self.tail("live",r.first,r,exclude=first.root).action
                actual=self.b.get((*k,a))
                y=first.ending if a is None else (actual.ending if actual else None)
            self._projection[k]=a,y
        return self._projection[k]

    def opening_values(self,o,exclude=None):
        key=o,exclude
        if key in self.cache:
            return self.cache[key]
        s=[]; c=[]
        for a in range(4):
            near=self.initial_near(o,a,exclude)
            s.append(observations((d,v.root,v.ordinary,v.ending) for d,_,v in near))
            c.append(observations((d,v.root,v.ordinary,self.project(v)[1]) for d,_,v in near))
        self.cache[key]=(tuple(s),tuple(c))
        return self.cache[key]

    @staticmethod
    def best(o,s,c):
        direct=tuple(0. if a==o.was else p.mean for a,p in enumerate(s))
        live=tuple(v.mean if v.mass else direct[a] for a,v in enumerate(c))
        a=max(range(4),key=lambda a:(max(direct[a],live[a]),a==o.tried,a==o.was,-a))
        return a,direct,live

    def propose(self,mode,o):
        s,c=self.opening_values(o)
        a,direct,live=self.best(o,s,c)
        evidence=tuple(sorted({r for p in (*s,*c) for r in p.roots}))
        return dict(action=a,continue_=live[a]>direct[a],tail="live",origin=evidence,
                    first_only=direct,reactive=live,coverage=tuple((p.mass,p.unknown) for p in c),
                    bounds=tuple(p.bounds for p in c))

    def ask(self,q):
        o=q.opening
        s,c=self.opening_values(o,exclude=q.root)
        a=q.first
        _,direct,joint=self.best(o,s,c)
        rival=max(v for k,v in enumerate(map(max,zip(direct,joint))) if k!=a)
        record=self.a.get((q.root,a))
        if q.second is None:
            prev=s[a]
            # The root's actual ordinary episode is already observed.
            base=self.a[q.root,o.was].ordinary
            gap=max(direct[a],joint[a])-rival
            changes=[switch(gap,max(prev.after(sign(y,base)),joint[a])-rival) for y in range(4)]
        else:
            second=q.second
            p=record.response
            estimates=tuple(self.terminal_near(p,j,exclude=q.root) for j in range(4))
            rival_tail=max(0.,max(v.mean for k,v in enumerate(estimates) if k not in (second,p.base_action)))
            prev=estimates[second]
            gap=prev.mean-rival_tail
            resolves=self.project(record)==(second,None)
            changes=[]
            for y in range(4):
                delta=switch(gap,prev.after(sign(y,record.ending))-rival_tail)
                if resolves:
                    # One previously unobserved response-policy endpoint becomes known.
                    new=max(direct[a],c[a].after(sign(y,record.ordinary)))
                    delta+=switch(max(direct[a],joint[a])-rival,new-rival)
                changes.append(delta)
        impact=sum(p*v for p,v in zip(prev.possible(),changes))
        benefit=max(direct[a],joint[a]) if q.second is None else prev.mean
        return dict(impact=impact,benefit=benefit,prior=prev.possible(),prior_roots=prev.roots,
                    unresolved=c[a].unknown,comparisons=c[a].mass,
                    could_change=tuple(bool(x) for x in changes))


def switch(old,new):
    return (1+abs(new)) if (old>0)!=(new>0) else 0.
