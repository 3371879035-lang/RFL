"""Prospective rival reads of real feedback, calibrated only by physical outcomes."""
from dataclasses import dataclass
from math import exp,log

from rfl_third import make_local


@dataclass(frozen=True)
class Example:
    case: int
    x: tuple
    action: int
    response: tuple
    ending: int


def width(rows):
    return tuple(max(r)-min(r) or 1 for r in zip(*rows))


def distance(a,b,w):
    return sum(abs(q-z)/d for q,z,d in zip(a,b,w))


def nearest(options,key,n):
    taken=[]
    used=set()
    for d,row in sorted(((key(row),row) for row in options),key=lambda v:v[0]):
        if row.case in used:
            continue
        taken.append((d,row))
        used.add(row.case)
        if len(taken)==n:
            break
    return taken


def predict_ending(neighbors):
    n=[.5]*4
    for d,z in neighbors:
        n[z.ending]+=1/(1+d)
    return tuple(x/sum(n) for x in n)


def record_set(rows):
    return tuple((r.case,r.x[0],r.action) for _,r in rows)


def beats_both(y,current,parent):
    return y!=current and y!=parent and y&(current|parent)==(current|parent)


def probability(p,current,parent):
    return sum(w for y,w in enumerate(p) if beats_both(y,current,parent))


def sigmoid(x):
    if x>=0:
        return 1/(1+exp(-x))
    g=exp(x)
    return g/(1+g)


class Notebook:
    """Actual past data scoped to an installed actor and parent; no unseen draws."""
    def __init__(self):
        self.edges={}
        self.log_odds=0.
        self.reports=[]

    def receive(self,receipt,after_tick=-1):
        for s in receipt["trace"]:
            r=make_local(receipt["case"],s)
            if r.x[0]>=after_tick:
                data=Example(r.case,r.x,r.action,r.effect,receipt["result"])
                self.edges.setdefault(data,data)

    def predict(self,case,x,actions,n):
        rows=[r for r in self.edges if r.case!=case]
        v=width([r.x for r in rows]+[x])
        ew=width([r.response for r in rows])
        d=lambda r:distance(x,r.x,v)
        forecasts={}
        for a in actions:
            same=[r for r in rows if r.action==a]
            direct=nearest(same,d,n)
            z=None
            mechanism=[]
            if direct:
                weights=[1/(1+gap) for gap,_ in direct]
                z=tuple(sum(w*r.response[j] for w,(_,r) in zip(weights,direct))/sum(weights)
                        for j in range(len(direct[0][1].response)))
                mechanism=nearest(rows,lambda r:d(r)+distance(z,r.response,ew),n)
            forecasts[a]=dict(local=predict_ending(mechanism),whole=predict_ending(direct),
                              predicted_step=z,bridge_roots=record_set(mechanism),whole_roots=record_set(direct))
        return forecasts

    def observe(self,forecast,y,case,a):
        before=self.log_odds
        l,w=forecast["local"][y],forecast["whole"][y]
        self.log_odds+=(log(w)-log(l))
        read=dict(case=case,action=a,result=y,local_likelihood=l,whole_likelihood=w,
                  before=before,increment=log(w)-log(l),after=self.log_odds)
        self.reports.append(read)
        return read


def choose(forecasts,current,parent,notebook,arm,u,v):
    """The same public predictions and random draws can be read in different ways."""
    maximal={}
    goodness={}
    for k in ("local","whole"):
        g={a:probability(p[k],current,parent) for a,p in forecasts.items()}
        best=max(g.values())
        tied=[a for a,z in g.items() if z==best]
        maximal[k]=tied[int(v*len(tied))]
        goodness[k]=g
    feedback_p=sigmoid(notebook.log_odds)
    p={"local_read":0.,"whole_read":1.,"equal_trust":.5,"feedback_trust":feedback_p}[arm]
    adviser="whole" if u<p else "local"
    equal="whole" if u<.5 else "local"
    return dict(selected=maximal[adviser],adviser=adviser,whole_chance=p,log_odds=notebook.log_odds,
                ranked=maximal,goodness=goodness,without_calibration=maximal[equal],u=u,v=v)
