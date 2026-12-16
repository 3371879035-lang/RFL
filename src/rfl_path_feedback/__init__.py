"""Learn how an actual action perturbation travels, not just its eventual sign."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from math import exp,log

from rfl_calibration import distance,width
from rfl_consequence_scope import Head,coords,entropy,expected,unit
from rfl_scope_learning import Context,Scoped,past


VIEWS=("terminal","initial","work_flow","heat_flow")


def sign(x):
    return int(x>0)-int(x<0)


@dataclass(frozen=True)
class Effect:
    immediate: tuple[int,int]
    later: tuple[int|None,int|None]

    def mode(self,view):
        g,h=self.immediate
        dn,tn=self.later
        if view=="initial":
            return self.immediate
        return (g,dn) if view=="work_flow" else (h,tn)


@dataclass(frozen=True)
class Receipt:
    fact: object
    path: Effect

    @property
    def family(self):
        k=self.fact.context.key
        return k.was,k.try_,self.fact.nominal


def observed(fact,basis,attempt):
    """Only physical observations on the common clock; not hidden job data or terminal goals."""
    t=fact.context.key.t
    a,b=basis["trace"],attempt["trace"]
    first=(sign(b[t]["made"]-a[t]["made"]),sign(b[t]["heat"]-a[t]["heat"]))
    if t+2>=min(len(a),len(b)):
        return Receipt(fact,Effect(first,(None,None)))
    work=sum(b[j]["made"]-a[j]["made"] for j in range(t,t+3))
    return Receipt(fact,Effect(first,(sign(work),sign(b[t+2]["heat"]-a[t+2]["heat"]))))


class Donors:
    def __init__(self,receipts):
        pool=defaultdict(Counter)
        modes=defaultdict(Counter)
        for r in receipts:
            f=r.family
            a=r.fact.actual
            pool[f][a]+=1
            for view in VIEWS[1:]:
                modes[f,view,r.path.mode(view)][a]+=1
        self.ratios={}
        for k,m in modes.items():
            counts=pool[k[0]]
            prior=unit(tuple(counts[j]+.25 for j in range(4)))
            self.ratios[k]=tuple((m[j]+4*p)/(sum(m.values())+4)/p for j,p in enumerate(prior))

    def likelihood(self,family,view,mode):
        # Donor relative likelihood, not a replacement for the receiving terminal law.
        return self.ratios.get((family,view,mode),(1.,)*4)


def mixer(rows,w):
    return tuple(sum(a*b[j] for a,b in zip(w,rows)) for j in range(4))


def js(p,q):
    return max(0.,entropy(tuple((a+b)/2 for a,b in zip(p,q)))-(entropy(p)+entropy(q))/2)


def trust(mode,loglik):
    names=("terminal",) if mode=="terminal" else (VIEWS[:2] if mode=="initial" else VIEWS)
    logs=tuple(loglik[n]-(log(len(names)-1) if i else 0.) for i,n in enumerate(names))
    mass=unit(tuple(exp(x-max(logs)) for x in logs))
    return names,mass


class HeadWithPath:
    def __init__(self,scope,reference,receipts,donors,mode,loglik):
        self.reference=reference
        self.terminal=Head(scope,reference,True)
        self.keys=self.terminal.keys
        self.models=self.terminal.models
        self.donors=donors
        self.names,self.weights=trust(mode,loglik)
        self.paths=defaultdict(list)
        for r in receipts:
            self.paths[r.family].append(r)
        self.scales={f:width([r.fact.context.x for r in batch]) for f,batch in self.paths.items()}
        self.n=scope.n
        self.cache={}

    def laws(self,p):
        if p in self.cache:
            return self.cache[p]
        x=coords(p)
        rivals=self.models[p.key]
        cuts=tuple(h.at(x) for h in rivals.alternatives)
        baseline=tuple(mixer(tuple(q[y] for q in cuts),rivals.weights) for y in range(4))
        # Keep the terminal-only comparison bit-for-bit via its own policy head below.
        views={"terminal":baseline}
        details={}
        nearest={}
        for y in range(4):
            f=p.key.was,p.key.try_,y
            choices=self.paths.get(f,())
            w=self.scales.get(f,())
            near=sorted((distance(p.x,r.fact.context.x,w)+sum(a!=b for a,b in
                         zip(p.lineage,r.fact.context.lineage)),i,r)
                        for i,r in enumerate(choices))[:self.n]
            nearest[y]=(f,near)
        for name in self.names[1:]:
            alt=[]
            for y,parent in enumerate(baseline):
                f,near=nearest[y]
                modes=Counter()
                for d,_,r in near:
                    modes[r.path.mode(name)]+=1/(1+d)
                if modes:
                    mass=unit(tuple(modes.values()))
                    adjusted=tuple(unit(tuple(a*b for a,b in zip(parent,self.donors.likelihood(f,name,z))))
                                   for z in modes)
                    alt.append(mixer(adjusted,mass))
                    info=sum(w*js(parent,q) for w,q in zip(mass,adjusted))
                    details[name,y]=dict(information=info,local_modes=tuple(modes),mode_mass=mass,
                                         conditional=adjusted,paired_references=tuple(r.fact.root for _,_,r in near))
                else:
                    alt.append(parent)
            views[name]=tuple(alt)
        result=views,details
        self.cache[p]=result
        return result

    def value(self,p):
        if len(self.names)==1:
            return self.terminal.value(p)
        laws,_=self.laws(p)
        y=self.reference.read(p)
        return sum(w*expected(y,laws[n]) for n,w in zip(self.names,self.weights))

    def probe(self,q):
        p=q.context
        if p.key not in self.models:
            return None
        y=q.nominal
        laws,information=self.laws(p)
        reference=self.reference.read(p,exclude=q.root)
        values=tuple(expected(reference,laws[n]) for n in self.names)
        used=sum(w for w,v in zip(self.weights,values) if v>0)
        opposition=2*used*(1-used) if min(values)<=0<max(values) else 0.
        ranks=[(w*information.get((n,y),{}).get("information",0.), n)
               for n,w in zip(self.names[1:],self.weights[1:])]
        strongest=max(ranks,default=(0.,"terminal"))[1]
        utility=sum(s for s,_ in ranks)*opposition
        return dict(priority=utility,opposition=opposition,view=strongest,values=values,weights=self.weights,
                    detail=information.get((strongest,y)),predictions={n:laws[n][y] for n in self.names})


@dataclass(frozen=True)
class PathActor(Scoped):
    head: HeadWithPath

    def choice(self,t,x,was,prefix):
        lineage=past(self.backbone,prefix)
        score,k=max(((self.head.value(Context(k,x,lineage)),k)
                     for k in self.head.keys.get((t,was),())),default=(0.,None))
        return k.try_ if score>0 else was
