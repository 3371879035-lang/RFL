"""Let earlier real forecasts and newer real answers determine reuse and the next test."""
from collections import defaultdict
from itertools import product
from math import exp,log
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent
V267=HERE.parent/"relation_memory_v267"
sys.path.insert(0,str(V267))
from memory import Ledger,pieces
from revision import CHASE_TERMS,plan,strategy,offered,category,dlt,allowed,reading,proposals,infer
from effect_memory import compare

C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"]
SCALES=(21,21,21,10,8,8,21,21,8,10)
def kernel(a,b):
    return exp(-sum(abs(x-y)/s for x,y,s in zip(a,b,SCALES))/(10*.35))
def sigmoid(x):
    if x>=0:return 1/(1+exp(-x))
    t=exp(x);return t/(1+t)
def smoothed(a):
    return [x/sum(a) for x in a]
def entropy(p):
    return -sum(x*log(x) for x in p)

class Memory(Ledger):
    def __init__(self):
        super().__init__();self.examined=defaultdict(list)
    def weight(self,q,x):
        ll=sum((1+kernel(x,a))/2*b for a,b in self.examined[q])
        return sigmoid(ll)
    def forecast(self,start,goal,x):
        ordinary=[1,1,1];relation=[1,1,1];extra=0
        for e in self.events.values():
            r=compare(e,start,goal)
            if r is None:continue
            y=r["y"];relation[y]+=1
            if plan(e["current"])==start:ordinary[y]+=1
            else:extra+=1
        d=smoothed(ordinary);r=smoothed(relation);w=self.weight((start,goal),x)
        mix=[(1-w)*p+w*q for p,q in zip(d,r)]
        js=max(0.,entropy(mix)-(1-w)*entropy(d)-w*entropy(r))
        return dict(**{"from":start,"to":goal},direct=d,relations=r,mixture=mix,
                    w=w,js=js,previous_direction=sum(ordinary)-3,extra=extra)
    def receive(self,incident,expectation):
        x=incident["atoms"];s=plan(incident["current"]);received=[]
        for o,f in zip(incident["grid"][1:],expectation,strict=True):
            t=plan(o["strategy"]);assert plan(f["from"])==s and plan(f["to"])==t
            y=category(dlt(incident["grid"][0]["run"]["req"],o["run"]["req"]))
            l=log(f["relations"][y])-log(f["direct"][y])
            if l!=0:self.examined[(s,t)].append((x,l))
            received.append(dict(label=y,log_ratio=l,subsequent_weight=self.weight((s,t),x)))
        self.deposit(incident)
        return received

def packet(record,current,original,history,mem):
    p=plan(current["chosen"]);x=record["point"]["atoms"];go=record["point"]["public"]["go"]
    w=offered(x,go,p,original,history)
    menu=(p,strategy(p[0],not p[1]),strategy(w,p[1]),strategy(w,not p[1]))
    expect=[mem.forecast(p,q,x) for q in menu[1:]]
    return dict(id=record["id"],menu=menu,expect=expect,information=max(x["js"] for x in expect))

def choose(ready,original,history,m,role):
    # ready is the genuine, ordered list of already-failed deployment states with an activation.
    # The scores use only previews; no alternative was run to build them.
    first=packet(*ready[0],original,history,m)
    choice=first
    if role=="active":
        for r,o in ready[1:]:
            p=packet(r,o,original,history,m)
            if round(p["information"],12)>round(choice["information"],12):choice=p
    return dict(chosen=choice,available=[e["id"] for e,_ in ready],earliest=first["id"],
                earliest_information=first["information"])

def infer_weighted(history,cycle,mem):
    groups=defaultdict(list)
    for v in history:
        groups[plan(v["from"]),plan(v["to"])].append(v)
    choices=[]
    for key,rows in groups.items():
        before,after=key
        if not any(e["y"]==2 and e["cycle"]==cycle for e in rows):continue
        q=proposals(rows,set(),4,False)
        terms=tuple(CHASE_TERMS)+tuple((e["column"],-1) for e in q)
        hypotheses={None:None}
        for a,b in product([x for x in rows if x["y"]==0],[x for x in rows if x["y"]==2]):
            for i,j in terms:
                x=reading(a["atoms"],i,j);y=reading(b["atoms"],i,j)
                if x!=y:hypotheses.setdefault((i,j,x+y,int(y<x)),(a["id"],b["id"]))
        weights={r["id"]:mem.weight(key,r["atoms"]) if "recorded_cells" in r else 1. for r in rows}
        seen=set()
        for test,pair in hypotheses.items():
            use=[x for x in rows if allowed(test,x["atoms"])]
            if not any(x["y"]==2 and x["cycle"]==cycle for x in use):continue
            ids=tuple(r["id"] for r in use)
            if ids in seen:continue
            seen.add(ids)
            yes=sum(weights[r["id"]] for r in use if r["y"]==2)
            no=sum(weights[r["id"]] for r in use if r["y"]==0)
            if yes<=no:continue
            rank=((yes-no)/(3+sum(weights[i] for i in ids)),yes,-int(test is not None),-len(after[0]))
            p={"from":before,"to":after,"test":test,"witness":pair,"cycle":cycle,
               "support":[r["id"] for r in use if r["y"]==2],"opposed":[r["id"] for r in use if r["y"]==0],
               "observed":len(use),"reuse_weights":{r["id"]:weights[r["id"]] for r in use if "recorded_cells" in r}}
            choices.append((rank,p))
    return max(choices,key=lambda x:x[0])[1] if choices else None

def suggest(mem,history,fresh,cycle,role):
    extra=mem.older_pairs(fresh,cycle)
    uncalibrated=infer(history+extra,cycle)
    if role=="full" or not extra:choice=uncalibrated
    else:choice=infer_weighted(history+extra,cycle,mem)
    return choice,dict(extra=extra,uncalibrated=uncalibrated,
            changed=pieces(uncalibrated)!=pieces(choice),
            read_weights=[mem.weight((plan(r["from"]),plan(r["to"])),r["atoms"]) for r in extra])
