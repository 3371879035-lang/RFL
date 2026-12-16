"""Derive and question laws of actual effect changes; no environment or training optimizer."""
from collections import Counter
from itertools import combinations
from math import lgamma
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
V262=HERE.parent/"revise_explanations_v262"
sys.path.insert(0,str(V262))
from learner import Bank,CHASE_TERMS
from executor import ScopeNet
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"]
Y=(1,0,2)

def cat_code(delta):
    return 1 if -1 in delta else 2 if 1 in delta else 0

def one(x,i,j,t):
    return int(2*(x[i]-(x[j] if j>=0 else 0))<=t)

def public_tests(rows,terms,cap):
    # Learn the threshold vocabulary from completed contrasting signs, not from future outcomes.
    ranks=[];n=len(rows)
    for i,j in terms:
        vals=[r["atoms"][i]-(r["atoms"][j] if j>=0 else 0) for r in rows]
        mids={x+y for u,x in enumerate(vals) for v,y in enumerate(vals[:u]) if x!=y
              and {rows[u]["y"],rows[v]["y"]}=={0,2}}
        for t in mids:
            cells=[[1,1,1],[1,1,1]];mask=0
            for k,r in enumerate(rows):
                b=int(2*vals[k]<=t);cells[b][r["y"]]+=1;mask|=b<<k
            if mask&1:mask^=(1<<n)-1
            e=sum(sum(lgamma(a) for a in v)-lgamma(sum(v)) for v in cells)
            ranks.append((-round(e,12),i,j,t,mask))
    out=[];used=set();ingredients=set()
    for e,i,j,t,m in sorted(ranks):
        if (i,j) in ingredients or m in used:continue
        used.add(m);ingredients.add((i,j));out.append((i,j,t))
        if len(out)==cap:break
    return tuple(out)

def mask_of(bits,degree):
    n=len(bits);mask=sum(int(v)<<i for i,v in enumerate(bits))
    if degree==2:
        for k,(i,j) in enumerate(combinations(range(n),2),n):
            mask|=(int(bits[i])&int(bits[j]))<<k
    return mask

class Basis:
    """Bitwise elimination with actual-event witnesses for a contradiction, no duplicate votes."""
    def __init__(self,features,degree):
        self.features=features;self.degree=degree
        self.basis={};self.names=[];self.anchor=None;self.contradiction=None
    def feature(self,x):
        return mask_of([one(x,*a) for a in self.features],self.degree)
    def reduce(self,x):
        if self.anchor is None:return 1,0,0
        m=self.feature(x)^self.anchor[0]
        y=self.anchor[1];w=1
        for i,(a,b,s) in sorted(self.basis.items(),reverse=True):
            if m>>i&1:m^=a;y^=b;w^=s
        return m,y,w
    def add(self,r):
        if self.contradiction is not None:return
        k=len(self.names);self.names.append(r["id"])
        val=Y[r["y"]]
        if self.anchor is None:
            self.anchor=(self.feature(r["atoms"]),val)
            return
        m,y,w=self.reduce(r["atoms"]);y^=val
        if m:self.basis[m.bit_length()-1]=(m,y,w^(1<<k))
        elif y:self.contradiction=[self.names[i] for i in range(len(self.names)) if ((w^(1<<k))>>i)&1]
    def code_at(self,x):
        if self.contradiction is not None or self.anchor is None:return None
        m,y,_=self.reduce(x)
        return None if m else y
    def snapshot(self):
        return dict(degree=self.degree,rank=len(self.basis),anchor=self.anchor,contradiction=self.contradiction)
    def deploy(self):
        return dict(kind="relative",inputs=self.features,degree=self.degree,anchor=self.anchor,
                    rows=[(i,a,b) for i,(a,b,_) in sorted(self.basis.items(),reverse=True)])

class Decoder:
    def __init__(self,spec):
        self.spec=spec;s=spec or {}
        self.relative=s.get("kind")=="relative"
        self.legacy=ScopeNet(s.get("expression")) if not self.relative else None
        self.inputs=s["inputs"] if self.relative else self.legacy.inputs
    def code(self,bits):
        s=self.spec
        m=mask_of(bits,s["degree"])^s["anchor"][0];y=s["anchor"][1]
        for k,a,b in s["rows"]:
            if m>>k&1:m^=a;y^=b
        return None if m else y
    def fire(self,bits):
        return self.code(bits)==2 if self.relative else self.legacy.fire(bits)
    def at(self,x):
        return self.fire([one(x,*a) for a in self.inputs])

class Policy:
    def __init__(self,spec,base=None,scope=(),macro=()):
        self.dec=Decoder(spec)
        self.scope=tuple(scope);self.macro=tuple(macro)
        self.entries=(self.scope,) if spec else ()
        if base is not None:
            self.base=SimpleNamespace(rep=(*base.rep,*self.dec.inputs),predictor=base.predictor)
            if spec is None:self.signature=base.identity
            else:
                words=[base.identity,self.scope,self.macro,{k:v for k,v in spec.items() if k!="proof"}]
                self.signature=hashlib.sha256(json.dumps(words,separators=(",",":")).encode()).hexdigest()
    def get(self,obs):
        m=len(self.scope)
        return self.macro if tuple(obs[:m])==self.scope and self.dec.fire(obs[m:]) else ()
    def at(self,x):
        return self.dec.at(x)

def relmeta(x,previous,features,roots):
    v=[one(x["atoms"],*t) for t in features]
    found=[]
    for b in previous:
        a=[one(b["atoms"],*t) for t in features]
        change=[i for i,p in enumerate(v) if a[i]!=p]
        tied=x["id"] in roots and b["id"] in roots and roots[x["id"]]==roots[b["id"]]
        if change:found.append((not tied,len(change),b["id"],change))
    if not found:return None
    f,n,ref,k=min(found)
    return dict(ref=ref,common_parent=not f,changed=k)

def choose(book,models,features,roots):
    menu=book.options;given=book.hist;ids=sorted(menu.keys()-book.taken)
    m=next((b for b in models if b.contradiction is None),None)
    states={}
    for i in ids:
        x=menu[i];relation=relmeta(x,given,features,roots)
        if m is None:level=(0,0,0)
        else:
            gain=m.reduce(x["atoms"])[0]!=0
            level=(int(gain),int(relation is not None and relation["common_parent"]),
                   -len(relation["changed"]) if relation is not None else -100)
        states[i]=(level,relation)
    best=max(a for a,_ in states.values());possible=[i for i in ids if states[i][0]==best]
    # Highest original predictive disagreement within the real rank/design tier.
    ks,_,coef,prob=book.view()
    bits=np.array([[(k>>book.pos[i])&1 for i in possible] for k in ks])
    p=coef[np.arange(len(ks))[:,None],bits]
    mix=np.sum(prob[:,None,None]*p,axis=0)
    info=-(mix*np.log(mix)).sum(axis=-1)+np.sum(prob[:,None]*(p*np.log(p)).sum(axis=-1),axis=0)
    j=max(range(len(possible)),key=lambda i:round(float(info[i]),12))
    return possible[j]

def run(past,menu,terms,features,roots,call,quota,method,yoke=None):
    book=Bank(past,menu,terms,True)
    models=[Basis(features,d) for d in C["degree"]] if method!="growth" and features else []
    for p in past:
        for k in models:k.add(p)
    journal=[]
    for j in range(min(quota,len(menu))):
        y=yoke[j]["fact"] if yoke is not None else None
        slot=(y["id"] if y is not None else choose(book,models,features,roots)) if models else (y["id"] if y else None)
        query,leaders=book.ask(slot)
        place=book.options[query["ticket"]]
        relative=relmeta(place,book.hist,features,roots)
        prediction=[k.code_at(place["atoms"]) for k in models]
        before=[k.snapshot() for k in models]
        f=call(query["ticket"]) if y is None else y
        if relative:
            v=next(v for v in book.hist if v["id"]==relative["ref"])
            relative.update(relative_outcome=Y[v["y"]]^Y[f["y"]])
        update=book.observe(f,leaders)
        for k in models:k.add(f)
        journal.append(dict(**query,fact=f,revision=update,comparison=relative,expected=prediction,before=before,
                            after=[k.snapshot() for k in models]))
    results=[k.snapshot() for k in models]
    b=next((k for k in models if k.contradiction is None),None)
    newgood=[v["id"] for v in book.hist if v["id"] in book.taken and v["y"]==2]
    if b and newgood and any(q["y"]==0 for q in book.hist):
        prop=b.deploy();prop["proof"]=newgood
    else:
        n=book.proposal();prop=None if n is None else dict(kind="growth",expression=n)
    return dict(journal=journal,proposal=prop,final_relations=results),book,models
