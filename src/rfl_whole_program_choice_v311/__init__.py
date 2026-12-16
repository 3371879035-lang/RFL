"""Cross-root hypotheses about which complete program to use at a real common prefix."""
from dataclasses import dataclass

from rfl_recurrence import measurement, subset_value


@dataclass(frozen=True)
class Case:
    root: int
    frame: tuple
    outcomes: tuple

    def effects(self):
        return tuple(subset_value(self.outcomes[0],y) for y in self.outcomes)


def frame(x,actual_prefix,intents):
    # The menu supplies current intent, never the result of an unexecuted action.
    return (*x,*(measurement(actual_prefix[-1]) if actual_prefix else (0,0,0,0)),*intents)


@dataclass(frozen=True)
class Choice:
    default: int
    axis: int|None=None
    twice: int=0
    left: int=0
    right: int=0

    def read(self,x):
        if self.axis is None:
            return self.default
        return self.left if 2*x[self.axis]<=self.twice else self.right


def best(values):
    return max(range(len(values)),key=lambda a:(values[a],-a))


def fit(rows,split):
    if not rows:
        return Choice(0)
    values=[r.effects() for r in rows]
    total=[sum(v) for v in zip(*values)]
    g=best(total)
    simple=Choice(g)
    if not split or len(rows)<2:
        return simple
    strongest=total[g]
    guess=simple
    for j in range(len(rows[0].frame)):
        order=sorted(range(len(rows)),key=lambda i:rows[i].frame[j])
        left=[0]*len(total)
        for i,k in zip(order,order[1:]):
            for a,z in enumerate(values[i]):
                left[a]+=z
            v,w=rows[i].frame[j],rows[k].frame[j]
            if v==w:
                continue
            right=[n-m for n,m in zip(total,left)]
            a,b=best(left),best(right)
            # Only propose conditions that change a decision and have factual support.
            strength=left[a]+right[b]
            if strength>strongest and a!=b:
                strongest=strength
                guess=Choice(g,j,v+w,a,b)
    return guess


def training(facts):
    rows=tuple(facts)
    fixed=fit(rows,False)
    conditional=fit(rows,True)
    act_ref,act_ctx=0,0
    if conditional.axis is not None:
        for r in rows:
            other=tuple(v for v in rows if v.root!=r.root)
            y=r.effects()
            act_ref+=y[fit(other,False).read(r.frame)]
            act_ctx+=y[fit(other,True).read(r.frame)]
    chosen=conditional if act_ctx>act_ref else fixed
    return fixed,chosen,(act_ref,act_ctx)


def questions(ordinary,rows,fixed,conditional,budget,seed):
    from random import Random

    # Only failures with a real fork and a goal still changeable there.
    pool=[r for r in ordinary.values() if r["fork"] and r["result"]!=3 and
          r["fork"]["view"][8]&~r["result"]]
    Random(seed).shuffle(pool)
    counts={}
    for r in rows:
        intents=r.frame[-len(r.outcomes):]
        counts[intents]=counts.get(intents,0)+1

    def score(r):
        x=tuple(r["fork"]["view"])
        intents=tuple(r["fork"]["actions"])
        return fixed.read(x)!=conditional.read(x),-counts.get(intents,0),(3^r["result"]).bit_count()

    return tuple(r["case"] for r in sorted(pool,key=score,reverse=True)[:budget])
