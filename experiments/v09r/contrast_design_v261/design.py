"""Observation and paired outcome models; no world or task score."""
from itertools import combinations,product
from math import lgamma,log
from collections import Counter
import numpy as np

METHODS=("joint","top_individual","sequential")
# The frozen V258 public primitive vocabulary: 10 readings, and same-unit contrasts.
TERMS=tuple((j,-1) for j in range(10))+tuple(p for g in ((0,1,2),(4,5,8),(6,7)) for p in combinations(g,2))

def label(d):
    return 0 if min(d)<0 else 2 if max(d)>0 else 1

def reading(o,i,j):
    return o[i]-(o[j] if j>=0 else 0)

def evaluate(a, atoms):
    i,j,t,flip=a
    return int(2*reading(atoms,i,j)<=t)^flip

def library(data,available,terms=TERMS):
    negative=[r for r in data if r["y"]==0];positive=[r for r in data if r["y"]==2]
    terms=list(terms)
    witnesses={}
    for a,b in product(negative,positive):
        for i,j in terms:
            x=reading(a["atoms"],i,j);y=reading(b["atoms"],i,j)
            if x!=y:witnesses.setdefault((i,j,x+y),(a["id"],b["id"]))
    seen=[r["atoms"] for r in data]+[r["atoms"] for r in available]
    grouped={}
    for (i,j,t),e in sorted(witnesses.items()):
        bits=[int(2*reading(o,i,j)<=t) for o in seen]
        flip=bits[0];bits=tuple(b^flip for b in bits)
        grouped.setdefault(bits,[]).append([i,j,t,flip,list(e)])
    return [[]]+list(grouped.values())

class Design:
    def __init__(self,history,tickets,terms=TERMS):
        self.rules=library(history,tickets,terms)
        self.h=np.arange(len(self.rules))
        self.alpha=np.ones((len(self.rules),2,3),dtype="int64")
        self.g={str(p["id"]):np.array([evaluate(x[0][:4],p["atoms"]) if x else 0 for x in self.rules])
                for p in history+tickets}
        for p in history:self.alpha[self.h,self.g[str(p["id"])],p["y"]]+=1
        integral=np.array([sum(sum(lgamma(int(x)) for x in n)-lgamma(int(n.sum()))+lgamma(3) for n in group)
                         for group in self.alpha])
        mask=len(self.rules)-1
        if mask:integral+=np.log([.5]+[.5/mask]*mask)
        w=np.exp(integral-integral.max())
        self.weight=w/w.sum()

    def table(self,plans):
        """Predict an ordered outcome string jointly, integrating repeated-cell uncertainty."""
        ids=np.asarray([[str(k) for k in e] for e in plans],dtype=object)
        n=ids.shape[1]
        bits=np.array([[self.g[k] for k in p] for p in ids]) # plans, positions, hypotheses
        words=np.array(list(product(range(3),repeat=n)))
        z=np.ones((len(plans),len(self.h),len(words)))
        for i in range(n):
            b=bits[:,i,:];prior=self.alpha[self.h,b]
            count=prior[:,:,words[:,i]].astype(float)
            total=prior.sum(2).astype(float)
            for j in range(i):
                common=(b==bits[:,j,:])
                total+=common
                count+=common[:,:,None]*(words[:,i]==words[:,j])[None,None,:]
            z*=count/total[:,:,None]
        return z

    def info(self,plans):
        q=self.table(plans)
        marginal=(q*self.weight[None,:,None]).sum(1)
        ent=lambda u:-(u*np.log(u)).sum(-1)
        return (ent(marginal)-(ent(q)*self.weight[None,:]).sum(1)).tolist()

    def score(self,o,unseen=False):
        if not unseen:
            a=self.alpha[self.h,self.g[str(o["id"])]]
            w=(a/a.sum(1,keepdims=True)).T@self.weight
            return w.tolist()
        # Equivalent-on-design aliases may diverge outside it; retain those alternatives.
        mixture=np.zeros(3)
        ambiguous=0
        for i,v in enumerate(self.rules):
            g=Counter(evaluate(a[:4],o["atoms"]) for a in v) if v else Counter({0:1})
            if len(g)>1:ambiguous+=1
            for b,m in g.items():
                d=self.alpha[i,b];mixture+=self.weight[i]*m/d.sum()/sum(g.values())*d
        return dict(p=mixture.tolist(),ambiguous_groups=ambiguous)

    def feed(self,e):
        g=self.g[str(e["id"])]
        counts=self.alpha[self.h,g]
        self.weight*=counts[:,e["y"]]/counts.sum(1)
        self.weight/=self.weight.sum()
        self.alpha[self.h,g,e["y"]]+=1

    def select(self,kind,ids,k):
        ids=sorted(map(str,ids));k=min(k,len(ids))
        if kind=="joint":
            plans=list(combinations(ids,k))
            scores=self.info(plans);j=max(range(len(plans)),key=lambda q:round(scores[q],13))
            return plans[j],scores[j]
        scores=self.info([(s,) for s in ids])
        order=sorted(range(len(ids)),key=lambda n:(-round(scores[n],13),ids[n]))[:k]
        return tuple(ids[n] for n in order),sum(scores[n] for n in order)

    def proposal(self,history,new_ids):
        choices=[]
        for i,rules in enumerate(self.rules[1:],1):
            for side in (0,1):
                facts=[r for r in history if evaluate(rules[0][:4],r["atoms"])==side]
                opp=[r for r in history if evaluate(rules[0][:4],r["atoms"])!=side]
                supports=[r["id"] for r in facts if r["y"]==2 and r["id"] in new_ids]
                signs=Counter(v["y"] for v in facts)
                contrary=[r["id"] for r in opp if r["y"]==0]
                if not supports or not contrary or signs[2]<=signs[0]:continue
                choices.append((float(self.weight[i]),len(supports),-i,-side,
                    dict(hypothesis=i,branch=side,aliases=rules,repairs=supports,other_harms=contrary)))
        return max(choices,key=lambda v:v[:4])[-1] if choices else None

def inquiry(arm,past,pool,call,waves=2,quota=3,terms=TERMS):
    hist=list(past);avail=list(pool);journals=[];tested=set();current=None
    for _ in range(waves):
        if not avail:break
        by={str(v["id"]):v for v in avail}
        state=Design(hist,avail,terms)
        current=state
        before=state.weight.tolist()
        result=[];decision=[]
        uses=sorted(by)
        if arm!="sequential":
            plan,quality=state.select(arm,uses,quota)
            decision.append(dict(ids=plan,predicted_information=quality))
        for _ in range(min(quota,len(by))):
            if arm=="sequential":
                plan,quality=state.select(arm,uses,1)
                j=plan[0];decision.append(dict(ids=plan,predicted_information=quality))
            else:j=plan[len(result)]
            expected=state.score(by[j])
            got=call(j)
            assert got["id"]==j
            state.feed(got)
            result.append(dict(ticket=j,forecast=expected,receipt=got,after=state.weight.tolist()))
            uses.remove(j);tested.add(j)
        journals.append(dict(rules=state.rules,prior=before,decisions=decision,trials=result,posterior=state.weight.tolist()))
        hist += [e["receipt"] for e in result]
        avail=[v for v in avail if v["id"] not in tested]
    if current is None:current=Design(hist,[],terms)
    return dict(journal=journals,proposal=current.proposal(hist,tested),
                tested=sorted(tested)),current
