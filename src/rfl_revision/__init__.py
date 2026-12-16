"""Persistent practice with local, outcome-tested trust in inherited knowledge."""
from collections import defaultdict
from dataclasses import dataclass
from math import exp,log

from rfl_adaptive_practice import SparsePractice,observations
from rfl_calibration import distance,width


@dataclass(frozen=True)
class Comparison:
    root: int
    key: tuple
    x: tuple
    inherited_probability: float
    recent_probability: float

    @property
    def log_ratio(self):
        return log(self.recent_probability)-log(self.inherited_probability)


def sigmoid(z):
    if z>=0:
        return 1/(1+exp(-z))
    q=exp(z)
    return q/(1+q)


def initial_context(o,a):
    return ("first",a),(*o.x,o.was)


def response_context(r,a):
    return ("second",r.first.tried,a),(*r.first.x,r.first.was,*r.current,r.base_action,*r.measured)


class Revision:
    def __init__(self,comparisons,n):
        self.by_key=defaultdict(list)
        for v in comparisons:
            self.by_key[v.key].append(v)
        self.ranges={k:width([v.x for v in data]) for k,data in self.by_key.items()}
        self.n=n
        self.cache={}

    def read(self,key,x,exclude=None):
        k=key,x,exclude
        if k not in self.cache:
            scale=self.ranges.get(key,())
            # Matched action and observed context. Root IDs do not enter distance.
            near=sorted((distance(x,v.x,scale)/len(x),-i,v)
                        for i,v in enumerate(self.by_key.get(key,())) if v.root!=exclude)[:self.n]
            odds=sum(v.log_ratio/(1+d) for d,_,v in near)
            self.cache[k]=sigmoid(odds),tuple(v.root for _,_,v in near),odds
        return self.cache[k]


class PersistentPractice(SparsePractice):
    def __init__(self,archive_first,archive_tail,new_first,new_tail,comparisons,n,window,mode):
        super().__init__((*archive_first,*new_first),(*archive_tail,*new_tail),n)
        self.archive_first=frozenset((r.root,r.where.tried) for r in archive_first)
        self.archive_tail=frozenset((r.root,r.response.first.tried,r.action) for r in archive_tail)
        self.recent_first=frozenset((r.root,r.where.tried) for r in new_first[-window:])
        self.recent_tail=frozenset((r.root,r.response.first.tried,r.action) for r in new_tail[-window:])
        self._near_cache={}
        self._split_cache={}
        self.weights=Revision(comparisons,n)
        self.mode=mode

    def split(self,kind,frame,a,exclude):
        k=kind,frame,a,exclude
        if k in self._split_cache:
            return self._split_cache[k]
        if kind=="first":
            rows=self.given.get(a,())
            archives,recent=self.archive_first,self.recent_first
            ids=lambda r:(r.root,r.where.tried)
            gap=lambda r:self.initial_distance(frame,r.where)
        else:
            rows=self.suffix.get((frame.first.tried,a),())
            archives,recent=self.archive_tail,self.recent_tail
            ids=lambda r:(r.root,r.response.first.tried,r.action)
            def gap(v):
                r=v.response
                return (self.initial_distance(frame.first,r.first)
                        +distance(frame.current,r.current,self.scales[1])/len(frame.current)
                        +distance(frame.measured,r.measured,self.scales[2])/len(frame.measured)
                        +(frame.base_action!=r.base_action))
        full=sorted((gap(r),i,r) for i,r in enumerate(rows) if r.root!=exclude)
        old=[v for v in full if ids(v[-1]) in archives][:self.n]
        new=[v for v in full if ids(v[-1]) in recent][:self.n]
        data=tuple(full[:self.n]),tuple(old),tuple(new)
        self._split_cache[k]=data
        return data

    def nearest(self,kind,frame,a,exclude):
        k=kind,frame,a,exclude
        if k in self._near_cache:
            return self._near_cache[k]
        all_rows,old,new=self.split(kind,frame,a,exclude)
        if self.mode=="pooled":
            result=all_rows
        elif self.mode=="recent":
            result=new or old or all_rows
        elif not (old and new):
            result=new or old or all_rows
        else:
            response=initial_context(frame,a) if kind=="first" else response_context(frame,a)
            alpha=self.weights.read(*response,exclude=exclude)[0]
            # Normalize the within-source similarity; archive size alone cannot win.
            sm=lambda seq:sum(1/(1+d) for d,_,_ in seq)
            x,y=sm(old),sm(new)
            # Preserve a real effective sample size; this is a prediction weight, not fabricated data.
            mass=(1-alpha)*x+alpha*y
            def reweight(seq,w,denom):
                if w==0.:
                    return ()
                return tuple(((1+d)*denom/(mass*w)-1,j,v) for d,j,v in seq)
            result=(*reweight(old,1-alpha,x),*reweight(new,alpha,y))
        self._near_cache[k]=result
        return result

    def initial_near(self,o,a,exclude):
        return self.nearest("first",o,a,exclude)

    def terminal_near(self,r,a,exclude=None):
        k=r,a,exclude
        if k not in self._tail_cache:
            v=self.nearest("second",r,a,exclude)
            self._tail_cache[k]=observations((d,p.root,p.previous,p.ending) for d,_,p in v)
        return self._tail_cache[k]

    def reads(self,q):
        if q.second is None:
            kind,frame,a="first",q.opening,q.first
            where=initial_context(frame,a)
            def base(r): return r.ordinary
        else:
            kind,frame,a="second",self.a[q.root,q.first].response,q.second
            where=response_context(frame,a)
            def base(r): return r.previous
        _,old,new=self.split(kind,frame,a,q.root)
        weight,anchors,odds=self.weights.read(*where,exclude=q.root)
        if not (old and new):
            return dict(key=where[0],x=where[1],old=None,recent=None,weight=None,support=anchors,odds=odds)
        p,q1=tuple(observations((d,r.root,base(r),r.ending) for d,_,r in bank)
                   for bank in (old,new))
        return dict(key=where[0],x=where[1],old=p.possible(),recent=q1.possible(),weight=weight,
                    support=anchors,odds=odds,old_vote=p.mean,recent_vote=q1.mean)
