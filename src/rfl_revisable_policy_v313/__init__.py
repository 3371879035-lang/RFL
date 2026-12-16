"""Generate and test a delayed transfer, without learning neural weights."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log
from random import Random


MODES = ("global", "state", "history")


def step_values(step):
    if isinstance(step, dict):
        at = step["at"]
        return (at["action"], step["made"], step["heat"]-at["x"][1],
                int(step["damaged"]), int(step["missed"]))
    return (step.at.action, step.made, step.heat-step.at.x[1],
            int(step.damaged), int(step.missed))


def history(prefix):
    return tuple(v for step in reversed(prefix) for v in step_values(step))


def edge(x, intents, start, target):
    return (*x, intents[start], intents[target])


@dataclass(frozen=True)
class Question:
    root: int
    tick: int
    start: int
    target: int
    state: tuple
    past: tuple
    gap: int


@dataclass(frozen=True)
class Fact:
    question: Question
    before: int
    after: int | None

    @property
    def outcome(self):
        if self.after is None:
            return 3  # known non-gain, not a known loss or a tied result
        if self.before & ~self.after:
            return 0
        return 2 if self.after != self.before else 1


def options(row):
    if row["fork"] is None:
        return ()
    end = 3 ^ row["result"]
    trace = row["trace"]
    loss = {g: next((i for i, e in enumerate(trace) if e[k]), len(trace)-1)
            for g,k in ((1,"missed"),(2,"damaged")) if g & end}
    proposals = []
    for t, (step,route) in enumerate(zip(trace,row["route"],strict=True)):
        x = step["at"]["x"]
        if t<=row["fork"] or (end and not (x[-1] & end)):
            continue
        start = route["member"]
        intents = route["intents"]
        gap = min((v-t for g,v in loss.items() if x[-1]&g),default=0)
        past = history(trace[:t])
        for target, a in enumerate(intents):
            if a != intents[start]:
                proposals.append(Question(row["case"],t,start,target,edge(x,intents,start,target),past,gap))
    return tuple(proposals)


def questions(row):
    return options(row) if row["result"]!=3 else ()


def bound_from_success(row,seed):
    candidates = options(row) if row["result"]==3 else ()
    return Fact(Random(seed+row["case"]).choice(candidates),3,None) if candidates else None


def counts(rows):
    c = Counter(rows)
    return tuple(c[i] for i in range(4))


def mean(c):
    loss,same,gain,bound = c
    a = loss+same+2
    return ((gain+1)*a-(a+bound)*(loss+1))/((sum(c)+3)*a)


def loo(c,examples=None):
    loss,same,gain,bound = c
    ng = (loss+same+bound+1)/(sum(c)+2)
    p = (ng*loss/(loss+same+1),ng*same/(loss+same+1),gain/(sum(c)+2),ng)
    return sum(n*log(q) for n,q in zip(c if examples is None else examples,p) if n)


@dataclass(frozen=True)
class Pattern:
    start: int
    target: int
    total: tuple
    axis: int = -1
    bound: int = 0
    left: tuple = ()
    right: tuple = ()

    def predict(self,state,past):
        if self.axis<0 or self.axis>=len(state)+len(past):
            return mean(self.total)
        v = state[self.axis] if self.axis<len(state) else past[self.axis-len(state)]
        return mean(self.left if 2*v<=self.bound else self.right)


def explain(start,target,rows,mode):
    y = tuple(f.outcome for f in rows)
    total = counts(y)
    best = Pattern(start,target,total)
    if mode=="global":
        return best
    x = tuple(q.question.state + (q.question.past if mode=="history" else ()) for q in rows)
    high = loo(total)
    for axis in range(max(map(len,x))):
        seq = sorted((v[axis],i) for i,v in enumerate(x) if len(v)>axis)
        if len(seq)<2 or seq[0][0]==seq[-1][0]:
            continue
        yes = [0,0,0,0]
        no = list(counts(y[i] for _,i in seq))
        missed = loo(total,tuple(n-o for n,o in zip(total,no)))
        for (a,i),(b,_) in zip(seq,seq[1:]):
            yes[y[i]]+=1
            no[y[i]]-=1
            if a!=b and (mean(yes)>0)!=(mean(no)>0):
                score = loo(yes)+loo(no)+missed
                if score>high+1e-12:
                    best,high = Pattern(start,target,total,axis,a+b,tuple(yes),tuple(no)),score
    return best


class Rule:
    def __init__(self,patterns):
        self.patterns = tuple(patterns)
        self.by_edge = {(v.start,v.target):v for v in self.patterns}

    def score(self,q):
        p = self.by_edge.get((q.start,q.target))
        return p.predict(q.state,q.past) if p else 0.

    def route(self,x,past,intents,start):
        results = []
        for j,a in enumerate(intents):
            p = self.by_edge.get((start,j))
            if p and a!=intents[start]:
                v = p.predict(edge(x,intents,start,j),past)
                if v>0:
                    results.append((v,-j,p))
        return max(results)[2] if results else None


def learn(facts,mode):
    groups=defaultdict(list)
    for f in facts:
        groups[f.question.start,f.question.target].append(f)
    return Rule(explain(i,j,groups[i,j],mode) for i,j in sorted(groups))


def ask(pool,book,seed):
    """Test disagreement after real failures; a question never supplies its own answer."""
    if not pool:
        return None
    state,full = (learn(book,m) for m in ("state","history"))
    use = Counter((f.question.start,f.question.target) for f in book)
    pool = list(pool)
    Random(seed).shuffle(pool)

    def rank(e):
        a,b = state.score(e),full.score(e)
        return (a>0)!=(b>0),abs(a-b),-use[e.start,e.target],-e.gap

    result = max(pool,key=rank)
    a,b = state.score(result),full.score(result)
    return result,(a,b)
