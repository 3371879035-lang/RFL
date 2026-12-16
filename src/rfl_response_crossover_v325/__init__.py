"""Learn continuations from actual crossed paths, not from unrelated terminal labels."""
from dataclasses import dataclass
from collections import defaultdict

from rfl_prospective_unknown_v323 import ACTIONS
from rfl_recurrence import subset_value

KEEP,DIRECT,OBSERVE,CHANGE_FOLLOW=range(4)
MODES=("live","immediate","blind","first_only","direct")


def width(rows):
    return tuple(max(1.,max(v)-min(v)) for v in zip(*rows))


def dist(a,b,scale):
    return sum(abs(x-y)/d for x,y,d in zip(a,b,scale,strict=True))/len(a)


def fit(items,view):
    return tuple((row,view(row)) for row in items)


class Local:
    def __init__(self,items,encode,y):
        self.rows=fit(items,encode)
        self.scale=width(x for _,x in self.rows)
        self.y=y

    def ask(self,x):
        w=2.
        v=0.
        for r,a in self.rows:
            d=(1+dist(x,a,self.scale))**-2
            w+=d
            v+=d*self.y(r)
        return v/w,len(self.rows)


def before(s):
    return (*s.past,*s.current)


@dataclass(frozen=True)
class Next:
    site:object
    first:int
    feedback:tuple
    current:tuple
    normal:int

    def context(self,mode):
        a=before(self.site)
        if mode=="blind":
            return a
        a=(*a,*self.feedback)
        return (*a,*self.current,self.normal) if mode=="live" else a


@dataclass(frozen=True)
class Follow:
    next:Next
    second:int
    base:int
    altered:int
    steps:tuple

    @property
    def value(self):
        return subset_value(self.base,self.altered)


class Tail:
    def __init__(self,rows=()):
        self.rows=tuple(rows)
        self.fit={}
        for view in ("blind","immediate","live"):
            groups=defaultdict(list)
            for r in self.rows:
                k=r.next.first,r.second,r.next.site.current[-1]
                groups[k].append(r)
            for k,f in groups.items():
                self.fit[view,k]=Local(f,lambda r:r.next.context(view),lambda r:r.value)

    def estimates(self,n,mode):
        x=n.context(mode)
        return tuple(self.fit[mode,(n.first,b,n.site.current[-1])].ask(x)
                     if (mode,(n.first,b,n.site.current[-1])) in self.fit else (0.,0) for b in ACTIONS)

    def read(self,n,mode):
        values=self.estimates(n,mode)
        pool=(b for b in ACTIONS if mode=="blind" or b!=n.normal)
        b=max(pool,key=lambda i:(round(values[i][0],12),-i))
        return (b if values[b][0]>1e-12 else None),values

    def clamp(self,a,b,order):
        """Same legal action tested on both branches. Rank only from already received histories."""
        i,j=(self.estimates(n,"live") for n in (a,b))
        p,q=(self.estimates(n,"immediate") for n in (a,b))
        def priority(r):
            u,v=i[r][0],j[r][0]
            opp=(u>0)!=(v>0)
            gap=abs(u-v)+abs(u-p[r][0])+abs(v-q[r][0])
            return (opp,round(gap,12),-i[r][1]-j[r][1])
        options=(r for r in order if r not in (a.normal,b.normal))
        r=max(options,key=priority)
        return r,priority(r)


@dataclass(frozen=True)
class Rehearsal:
    site:object
    proposal:int
    results:tuple
    steps:tuple


class Entry:
    """Choose whole programs using their independently practised results."""
    def __init__(self,rows=()):
        self.rows=tuple(rows)
        self.maps={}
        data=defaultdict(list)
        for r in self.rows:
            data[r.site.action,r.proposal,r.site.current[-1]].append(r)
        for k,values in data.items():
            for m in (DIRECT,OBSERVE,CHANGE_FOLLOW):
                self.maps[k,m]=Local(values,lambda r:before(r.site),
                                     lambda r,m=m:subset_value(r.results[0],r.results[m]))

    def pick(self,s,b,mode):
        k=s.action,b,s.current[-1]
        moves=(DIRECT,) if mode=="direct" else (DIRECT,OBSERVE,CHANGE_FOLLOW)
        q=tuple((m,self.maps[k,m].ask(before(s))[0]) if (k,m) in self.maps else (m,0.) for m in moves)
        m,v=max(q,key=lambda o:(round(o[1],12),-o[0]))
        return (m if v>1e-12 else KEEP),q


@dataclass(frozen=True)
class Learned:
    first:object
    tail:Tail
    entry:Entry

    def propose(self,s):
        out=[self.first.law(s,b)[0] for b in ACTIONS if b!=s.action]
        return max(out,key=lambda z:(round(z.direction,12),-z.trial)).trial

    def spec(self):
        return dict(ordinary=len(self.first.visits),pairs=len(self.first.facts),
                    tails=len(self.tail.rows),rehearsals=len(self.entry.rows))

