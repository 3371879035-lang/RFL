"""The readout which generates and retains action programs from actual observed branches."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import product

METHODS=("compose","random_compose","single")
MAX=5
ATOMS=tuple((i,) for i in range(16))

def task_delta(ref,out):
    return tuple(int(b)-int(a) for a,b in zip(ref["req"],out["req"]))

def mark(d):
    return -1 if -1 in d else int(1 in d)

def admissible(s):
    return 0<len(s)<=MAX and sum(t>=8 for t in s)<=1 and all(0<=t<16 for t in s)

def taken(out):
    """Read witnessed primitives and actual events, not predicted or planned tokens."""
    toks=out["tokens"]
    if not toks:return ()
    stop=next((i+1 for i,t in enumerate(toks) if t>=8),0)
    if not stop:
        stop=next((i+1 for i,z in enumerate(out["trace"][:len(toks)]) if z[3]),1)
    stop=max(stop,out.get("forced",0))
    s=tuple(toks[:stop])
    return s if admissible(s) else ()

@dataclass(frozen=True)
class Fragment:
    src:str
    context:tuple
    program:tuple
    effect:int

def separation(aa,bb):
    return (aa[0]^bb[0]).bit_count()+sum(x!=y for x,y in zip(aa[1:],bb[1:]))

class Memory:
    def __init__(self,archive):
        self.fragments=list(archive)
        self.stats=defaultdict(list)
        self.practiced={s.program for s in archive}

    def receipt(self,ref,ctx,asked,base,full,head):
        q=tuple(asked);e=mark(task_delta(base,full));h=mark(task_delta(head,full))
        got=taken(full)
        if got:
            self.fragments.append(Fragment(ref,ctx,got,e))
            self.practiced.add(got)
        self.practiced.add(q)
        # Incomplete favorable execution does not provide a witness for later actions;
        # actual harms still count even if terminal arrives early.
        self.stats[ctx,q].append((ref,e,h,full["forced"]==len(q)))

    def propose(self,method,ctx,slot,u,avoid):
        nearby={}
        for x in sorted((v for v in self.fragments if v.effect>0),
                        key=lambda v:(separation(ctx,v.context),v.src)):
            nearby.setdefault(x.program,x)
        nearby=list(nearby.values())[:8]
        candidates={s.program:dict(tag="echo",links=[[s.src,0,len(s.program)]]) for s in nearby}
        if slot==1 and method!="single":
            combo={}
            for a,b in product(nearby,repeat=2):
                if a.src==b.src:continue
                for i in range(1,len(a.program)+1):
                    for j in range(len(b.program)):
                        s=a.program[:i]+b.program[j:]
                        if admissible(s) and s not in self.practiced:
                            combo.setdefault(s,dict(tag="splice",links=[[a.src,0,i],[b.src,j,len(b.program)]],
                                                    distance=separation(ctx,a.context)+separation(ctx,b.context)))
            if combo:candidates=combo
        if not candidates or not any(x["tag"]=="splice" for x in candidates.values()):
            for s in ATOMS:candidates.setdefault(s,dict(tag="atom",links=[]))
        if method=="single":
            candidates={s:v for s,v in candidates.items() if len(s)==1}
        if avoid in candidates and len(candidates)>1:
            del candidates[avoid]
        size=len(candidates)
        keys=sorted(candidates)
        if method!="random_compose":
            def pri(s):
                k=candidates[s];history=self.stats.get((ctx,s),())
                signs=tuple(z[1] for z in history)
                if k["tag"]=="echo":
                    d=separation(ctx,next(x.context for x in nearby if x.program==s))
                else:d=k.get("distance",99)
                return (-1 in signs, len(history), d, -int(len(s)>1))
            front=min(pri(s) for s in keys);keys=[s for s in keys if pri(s)==front]
        s=keys[int(u*len(keys))];entry=candidates[s]
        return dict(program=s,candidates=size,consulted=len(keys),kind=entry["tag"],links=entry["links"])

    def policies(self):
        by=defaultdict(list)
        for (ctx,prg),r in self.stats.items():
            positive=sorted({n for n,a,h,full in r if a>0 and full})
            extra=sorted({n for n,a,h,full in r if h>0 and full})
            if not positive or any(a<0 or (len(prg)>1 and h<0) for n,a,h,c in r):
                continue
            if len(prg)>1 and not extra:continue
            by[ctx].append(dict(ctx=ctx,program=prg,positives=positive,tail=extra))
        return [min(v,key=lambda p:(-len(p["positives"]),len(p["program"]),p["program"]))
                for ctx,v in sorted(by.items())]
