"""Choose edges of a small tree of paid, observed legal preambles."""
from heapq import heappop,heappush
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V274=HERE.parent/"local_contradiction_learning_v274"
sys.path.insert(0,str(V274))
from local_head import LocalLearner,origins,receive,nested
from boundary import plan


def cut_fields(expr):
    if nested(expr):
        yield from cut_fields(expr[1])
        yield from cut_fields(expr[3])
    else:
        yield expr[0]
        if expr[1]>=0:yield expr[1]


def policy_fields(s):
    if s.get("kind")=="local-scope":
        yield from cut_fields(s["rule"])
        for k in ("D","O"):yield from policy_fields(s[k])
    else:
        for r in s["rules"]:
            if r.get("kind")=="relative":
                for k in ("default","other"):
                    a=r[k]
                    if a and a["test"] is not None:yield from cut_fields(a["test"])
                for a in r["cases"]:yield from cut_fields(a["test"])
            elif r["test"] is not None:
                yield from cut_fields(r["test"])


class Target:
    def __init__(self,agent,before,proposal,rows):
        self.agent=agent;self.before=before;self.proposal=proposal
        self.indices=sorted(set(policy_fields(proposal.state()))|set(policy_fields(before.state())))
        values=[r["atoms"] for r in rows]
        self.refs=[v for v in values if self.fits(v)]
        self.width={i:1+max(v[i] for v in values)-min(v[i] for v in values) for i in self.indices}

    def fits(self,atoms):
        return self.agent.outputs(atoms)==self.agent.pair and self.before.at(atoms)!=self.proposal.at(atoms)

    def __call__(self,raw):
        return bool(raw["point"] is not None and self.fits(raw["point"]["atoms"]))

    def dist(self,atoms):
        if not self.refs or not self.indices:return 0.
        if atoms is None:return 1e6
        return min(sum(abs(atoms[i]-r[i])/self.width[i] for i in self.indices)/len(self.indices) for r in self.refs)


def explore(roots, expose, moves, advance, goal, rank, budget, limit):
    """Only advance() executes. All priorities use the supplied observed node."""
    nodes=[];links=[];pool=[];new=[];queue=[]
    def add(pair,depth):
        raw,state=pair
        i=len(nodes);x=expose(state)
        hit=bool(goal(raw));g=round(rank(x),12)
        ready=tuple(moves(state)) if not hit and depth<limit else ()
        nodes.append(dict(index=i,depth=depth,raw=raw,reading=x,goal=hit,priority=g,moves=ready))
        pool.append(pair)
        if hit:new.append(i)
        for order,a in enumerate(ready):heappush(queue,(g,depth,i,order,a))
        return i
    for p in roots:add(p,0)
    while queue and len(links)<budget:
        _,d,parent,_,a=heappop(queue)
        raw,src=pool[parent]
        link=advance(raw,src,a,len(links))
        child=add(link,d+1)
        links.append(dict(parent=parent,child=child,action=a))
    reached=[pool[j] for j in new]
    return dict(roots=len(roots),edges=links,nodes=nodes,hit=new,steps=len(links)),reached,pool
