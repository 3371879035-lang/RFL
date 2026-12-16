"""Live physical counterexamples revise an executable scope; no optimizer and no environment."""
from collections import Counter
from itertools import combinations
from math import lgamma, log
from pathlib import Path
import json
import numpy as np

C=json.loads(Path(__file__).with_name("contract.json").read_bytes())
ARMS=C["arms"]
CHASE_TERMS=tuple((i,-1) for i in range(10))+tuple(p for g in ((0,1,2),(4,5,8),(6,7)) for p in combinations(g,2))
TABLES=(1,2,4,6,7) # all two-input non-projection truth tables up to complement

def label(ds):
    return 0 if min(ds)<0 else 2 if max(ds)>0 else 1

def value(x,i,j):
    return x[i]-(x[j] if j>=0 else 0)

def term(i,j,mid):
    return (0,i,j,mid)

def evaluate(code,x):
    if code[0]==0:return int(2*value(x,code[1],code[2])<=code[3])
    _,tab,a,b=code
    return (tab>>(evaluate(a,x)+2*evaluate(b,x)))&1

def probes(a,b,terms):
    for i,j in terms:
        u,v=value(a["atoms"],i,j),value(b["atoms"],i,j)
        if u!=v:yield term(i,j,u+v)

def make_gate(tab,a,b):
    if b<a:
        swap=(tab&9)|((tab&2)<<1)|((tab&4)>>1)
        a,b,tab=b,a,swap
    tab=min(tab,15-tab)
    return (1,tab,a,b)

class Bank:
    def __init__(self,past,options,terms,grow):
        self.options={x["id"]:x for x in options}
        row=past+options
        self.pos={x["id"]:i for i,x in enumerate(row)}
        assert len(self.pos)==len(row)
        self.obs=[x["atoms"] for x in row]
        self.full=(1<<len(row))-1
        self.terms=terms;self.grow=grow
        self.cached={};self.graph={}
        self.groups={0:(0,{})}
        self.hist=past[:];self.seed_ids={a["id"] for a in past}
        self.taken=set()
        self.ym=[0,0,0]
        for a in past:self.ym[a["y"]]|=1<<self.pos[a["id"]]
        for a,b in combinations(past,2):
            if a["y"]+b["y"]!=2 or a["y"]==1:continue
            for t in probes(a,b,terms):self.insert(t,1,("witness",a["id"],b["id"]))

    def bits(self,c):
        if c not in self.cached:
            if c[0]==0:
                self.cached[c]=sum(evaluate(c,o)<<k for k,o in enumerate(self.obs))
            else:
                _,tab,a,b=c
                u,v=self.bits(a),self.bits(b)
                possible=((self.full^u)&(self.full^v),u&(self.full^v),(self.full^u)&v,u&v)
                self.cached[c]=sum(q for i,q in enumerate(possible) if tab>>i&1)
        return self.cached[c]

    def insert(self,c,sz,proof):
        b=self.bits(c);flip=b&1;k=b^(self.full if flip else 0)
        if not k:return False
        old=self.groups.get(k)
        if old is not None and old[0]<sz:return False
        changed=old is None or old[0]>sz
        if changed:self.groups[k]=(sz,{})
        deps=self.groups[k][1]
        if c not in deps:
            deps[c]=flip
            self.graph.setdefault(c,(sz,proof))
        return changed

    def counts(self,k):
        return [[1+((self.full^k)&y).bit_count() for y in self.ym],
                [1+(k&y).bit_count() for y in self.ym]]

    def view(self):
        size_num=Counter(v[0] for v in self.groups.values())
        rank=[]
        for k,(sz,_) in self.groups.items():
            n=self.counts(k)
            m=sum(lgamma(3)-lgamma(sum(r))+sum(lgamma(c) for c in r) for r in n)
            m-=sz*log(2)+log(size_num[sz])
            rank.append((m,k,n))
        rank.sort(key=lambda a:(-round(a[0],12),self.groups[a[1]][0],a[1]))
        cap=C["grammar"]["max_groups"]
        kept=rank[:cap]
        # Keep the no-separation model available alongside model search.
        if all(r[1]!=0 for r in kept):kept[-1]=next(r for r in rank if r[1]==0)
        fit=np.array([v[0] for v in kept]);w=np.exp(fit-fit.max());w/=w.sum()
        counts=np.array([r[2] for r in kept])
        coeff=counts/counts.sum(axis=2,keepdims=True)
        return [r[1] for r in kept],counts,coeff,w

    def hint(self):
        g,_,_,w=self.view()
        return [dict(size=self.groups[k][0],mask=hex(k),p=float(z)) for k,z in zip(g[:5],w[:5])]

    def ask(self,forced=None):
        ks,counts,coef,prob=self.view()
        ids=sorted(self.options.keys()-self.taken)
        if forced is not None:
            assert forced in ids
            ids=[forced]
        indices=[self.pos[s] for s in ids]
        bits=np.array([[(k>>i)&1 for i in indices] for k in ks])
        pf=coef[np.arange(len(ks))[:,None],bits]
        mix=np.sum(prob[:,None,None]*pf,axis=0)
        information=-(mix*np.log(mix)).sum(axis=-1)+np.sum(prob[:,None]*(pf*np.log(pf)).sum(axis=-1),axis=0)
        k=max(range(len(ids)),key=lambda i:round(float(information[i]),12));j=self.pos[ids[k]]
        leaders=[(u,(u>>j)&1,counts[i,(u>>j)&1].tolist()) for i,u in enumerate(ks) if u]
        return dict(ticket=ids[k],prior=mix[k].tolist(),information=float(information[k])),leaders[:C["grammar"]["leaders"]]

    def observe(self,q,leaders):
        i=self.pos[q["id"]];y=q["y"]
        assert q["id"] in self.options and q["id"] not in self.taken
        assert self.obs[i]==q["atoms"] and label(q["delta"])==y
        promoted=[];expanded=0;new=0
        if y!=1:
            opp=2-y;contrasts=[a for a in self.hist if a["y"]==opp]
            if self.grow:
                leads=[(k,b,n,self.groups[k][0],min(self.groups[k][1])) for k,b,n in leaders]
                for k,b,n,sz,p in leads:
                    if n[opp]<=n[y]:continue
                    # Both actual receipts fell in the same previously predicted cell.
                    same=[a for a in contrasts if ((k>>self.pos[a["id"]])&1)==b]
                    if not same:continue
                    expanded+=1
                    e={}
                    for a in same:
                        for lit in probes(a,q,self.terms):e.setdefault(lit,a)
                    for t,a in e.items():
                        aid=a["id"];j=self.pos[aid]
                        self.insert(t,1,("witness",aid,q["id"]))
                        for tab in TABLES:
                            c=make_gate(tab,p,t);bits=self.bits(c)
                            if ((bits>>i)^(bits>>j))&1:
                                x=self.insert(c,sz+2,("counterexample",aid,q["id"],p,b,n))
                                if x:
                                    new+=1
                                    if len(promoted)<2:promoted.append(c)
            for a in contrasts:
                for t in probes(a,q,self.terms):self.insert(t,1,("witness",a["id"],q["id"]))
        self.ym[y]|=1<<i;self.taken.add(q["id"]);self.hist.append(q)
        return dict(contradicted_leaders=expanded,novel_partitions=new,examples=promoted,groups=len(self.groups))

    def proof(self,c,into):
        if c in into:return
        size,p=self.graph[c];into[c]=(size,p)
        if c[0]:
            self.proof(c[2],into);self.proof(c[3],into)

    def proposal(self):
        ks,n,_,w=self.view()
        ranked=[]
        for l,k in enumerate(ks):
            if not k:continue
            for side in (0,1):
                if n[l,side,2]<=n[l,side,0] or n[l,1-side,0]<2:continue
                reps=[r["id"] for r in self.hist if r["id"] in self.taken and r["y"]==2
                      and ((k>>self.pos[r["id"]])&1)==side]
                if not reps:continue
                ranked.append((l,k,side,reps))
        if not ranked:return None
        l,k,s,reps=min(ranked,key=lambda a:(-round(float(w[a[0]]),12),-len(a[3]),a[0],a[2]))
        size,a=self.groups[k]
        evid={}
        for t in a:self.proof(t,evid)
        return dict(size=size,mask=hex(k),branch=s,aliases=sorted(a.items()),supports=reps,p=float(w[l]),
                    proof=[[c,l,v] for c,(l,v) in sorted(evid.items())])

    def forecast(self,atoms,view=None):
        ks,_,cf,wt=view if view is not None else self.view()
        result=np.zeros(3)
        for l,k in enumerate(ks):
            a=self.groups[k][1]
            if a:
                choices=Counter(evaluate(c,atoms)^v for c,v in a.items())
                result+=wt[l]*sum(cf[l,i]*n for i,n in choices.items())/len(a)
            else:result+=wt[l]*cf[l,0]
        return result.tolist()

def run(past,menu,terms,call,budget,grow,yoke=None):
    book=Bank(past,menu,terms,grow);journal=[]
    for k in range(min(len(menu),budget)):
        if yoke is not None:
            q=yoke[k]["fact"]
            ask,leaders=book.ask(q["id"])
        else:
            ask,leaders=book.ask();q=call(ask["ticket"])
        after=book.observe(q,leaders)
        journal.append(dict(**ask,fact=q,revision=after))
    return dict(journal=journal,proposal=book.proposal(),leading=book.hint(),partitions=len(book.groups)),book
