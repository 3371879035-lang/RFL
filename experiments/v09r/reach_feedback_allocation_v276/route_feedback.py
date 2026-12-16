"""Interleaved real reach/ask with root-capped feedback about the next paid edge."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V275=HERE.parent/"targeted_actual_reach_v275"
sys.path.insert(0,str(V275))
from reach import Target
from boundary import allowed


def gates(s):
    def leaf(h):
        if h[0]=="local":
            yield from leaf(h[1]);yield from leaf(h[3])
        else:yield tuple(h)
    if s.get("kind")=="local-scope":
        yield from leaf(s["rule"])
        for p in ("D","O"):yield from gates(s[p])
        return
    for r in s["rules"]:
        if r.get("kind")=="relative":
            for x in r["cases"]:yield from leaf(x["test"])
            rv=[r["default"],r["other"]]
        else:
            rv=[r]
        for p in rv:
            if p is not None and p["test"] is not None:yield from leaf(p["test"])


class Context:
    def __init__(self,target):
        self.target=target
        self.tests=tuple(dict.fromkeys(g for p in (target.before,target.proposal,target.agent.D,target.agent.O)
                                      for g in gates(p.state())))

    def __call__(self,x):
        if x is None:return ()
        return (self.target.agent.outputs(x)==self.target.agent.pair,
                self.target.before.at(x)!=self.target.proposal.at(x),*(allowed(g,x) for g in self.tests))


class ArrivalMemory:
    def __init__(self):
        self.book=defaultdict(dict)

    def predict(self,key,a):
        old=self.book.get((key,a),{})
        return (1+sum(q/n for q,n in old.values()))/(2+len(old)),len(old)

    def observe(self,key,a,root,reached):
        cells=self.book[key,a]
        k,n=cells.get(root,(0,0))
        cells[root]=(k+int(reached),n+1)


def conduct(roots,expose,moves,advance,goal,geometry,context,episode,memory,active,
            budget,questions,depth_limit,ask):
    """ask() pays for a D/O pair on one of the actually available case states."""
    nodes=[];objects=[];edges=[];pending=[];answers=[];asked=set()
    attention=Counter();opened=Counter()
    def add(pair,d,r):
        node,state=pair
        x=expose(state)
        reached=bool(goal(node))
        i=len(nodes);legal=list(moves(state)) if not reached and d<depth_limit else []
        a=dict(index=i,depth=d,root=r,raw=node,reading=x,context=context(x),
               goal=reached,distance=geometry(x),moves=legal)
        nodes.append(a);objects.append(pair)
        if reached:
            opened[r]+=1
        pending.extend((i,j) for j in legal)
        return i
    for r,pair in enumerate(roots):add(pair,0,r)
    def rank(edge):
        i,a=edge;n=nodes[i];r=n["root"];p,known=memory.predict(n["context"],a)
        prior=1+n["distance"]
        cost=1+attention[r]+int(opened[r]>0)
        return p,known,prior,cost,-round(p/prior/cost,12)
    def tie(edge):
        i,j=edge
        return nodes[i]["depth"],i,j
    for j in range(questions):
        limit=budget*(j+1)//questions
        while pending and len(edges)<limit:
            ref=min(pending,key=lambda e:(round(nodes[e[0]]["distance"],12),*tie(e)))
            if active:
                score={e:rank(e) for e in pending}
                chosen=min(pending,key=lambda e:(score[e][-1],*tie(e)))
                simple=min(pending,key=lambda e:(-round(.5/score[e][2]/score[e][3],12),*tie(e)))
                raw_prob,seen,prior,cost,_=score[chosen]
            else:
                chosen=ref;simple=ref
                raw_prob,seen,prior,cost,_=rank(chosen)
            pending.remove(chosen)
            i,b=chosen;a=nodes[i];raw,state=objects[i]
            next_pair=advance(raw,state,b,len(edges))
            k=add(next_pair,a["depth"]+1,a["root"]);y=nodes[k]
            memory.observe(a["context"],b,(episode,roots[a["root"]][0]["id"]),y["goal"])
            edges.append(dict(parent=i,child=k,action=b,geometry_choice=ref,without_arrival_memory=simple,
                              p=raw_prob,source_roots=seen,distance=prior-1,attention=cost-1))
        menu=[i for i in range(len(nodes)) if i not in asked]
        result=ask(j,[(i,objects[i]) for i in menu],len(edges))
        if result is not None:
            i,answer=result;n=nodes[i]
            assert i in menu
            asked.add(i);attention[n["root"]]+=1
            if n["goal"]:opened[n["root"]]-=1
            answers.append(dict(index=i,block=j,paid_at_question=len(edges),root=n["root"],**answer))
    return dict(roots=len(roots),steps=len(edges),nodes=nodes,edges=edges,
                hit=[a["index"] for a in nodes if a["goal"]]),answers
