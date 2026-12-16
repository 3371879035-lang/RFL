"""Ongoing structural updates from real comparisons of complete continuation policies."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import hashlib,json,sys
HERE=Path(__file__).resolve().parent
V264=HERE.parent/"question_observation_v264"
V265=HERE.parent/"discriminating_practice_v265"
sys.path.insert(0,str(V264))
from observe import CHASE_TERMS,proposals
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"]

def strategy(word,again):
    return (tuple(int(x) for x in word),bool(again))
def plan(s):return strategy(s[0],s[1])
def dlt(a,b):return [int(y)-int(x) for x,y in zip(a,b)]
def category(d):
    return 0 if -1 in d else 2 if 1 in d else 1
def reading(a,i,j):
    return a[i]-(a[j] if j>=0 else 0)
def allowed(test,atoms):
    if test is None:return True
    i,j,t,side=test
    return (2*reading(atoms,i,j)<=t)==bool(side)

class Policy:
    def __init__(self,initial_id,macro,records=()):
        self.root=initial_id;self.origin=strategy(macro,True);self.rules=tuple(records)
        visible=[[r[k] for k in ("from","to","test")] for r in self.rules]
        self.id=initial_id if not visible else hashlib.sha256(
            json.dumps([initial_id,visible],separators=(",",":")).encode()).hexdigest()
    def at(self,atoms):
        f=self.origin
        for r in self.rules:
            if f==plan(r["from"]) and allowed(r["test"],atoms):f=plan(r["to"])
        return f
    def rewrite(self,r):
        return Policy(self.root,self.origin[0],(*self.rules,r))
    def state(self):
        return dict(id=self.id,root=self.root,origin=self.origin,rules=self.rules)

def offered(atom,go,current,origin,history):
    # Restore the actual original action in the active grid after any first-action change.
    word=current[0]
    if word!=origin[0]:return origin[0]
    mode=word[0]//8
    turn=(8*mode+(go[1-mode]%8-go[mode]%8)%8,)
    if turn==word:turn=(8*(1-mode),)
    menu=[(),turn]
    # Select the unresolved alternative in this observation group, then overall evidence.
    def cost(a):
        rows=[r for r in history if plan(r["from"])==current and plan(r["to"])[0]==a]
        return sum(r["atoms"][:10]==atom[:10] for r in rows),len(rows),len(a)
    return min(menu,key=cost)

def learn_receipts(event,arm,origin,cycle):
    """Expose every real comparison against a declared, actually executed cell."""
    p=plan(event["current"]);native=event["grid"]
    anchor=p if arm=="current" else origin
    lookup={plan(q["strategy"]):q for q in native}
    ref=lookup[anchor]
    rows=[]
    for q in native:
        s=plan(q["strategy"])
        if s==p:continue
        d=dlt(ref["run"]["req"],q["run"]["req"])
        rows.append(dict(id=event["id"]+f'/{q["cell"]}',cycle=cycle,atoms=event["atoms"],
            **{"from":p,"to":s},reference=anchor,source_policy=event["policy"],
            anchor_reply=ref["run"]["req"],alternative_reply=q["run"]["req"],delta=d,y=category(d)))
    return rows

def infer(history,cycle):
    grouped=defaultdict(list)
    for r in history:grouped[plan(r["from"]),plan(r["to"])].append(r)
    choices=[]
    for (start,goal),rows in grouped.items():
        if not any(e["y"]==2 and e["cycle"]==cycle for e in rows):continue
        q=proposals(rows,set(),4,False)
        terms=tuple(CHASE_TERMS)+tuple((w["column"],-1) for w in q)
        candidates={None:None}
        for a,b in product([x for x in rows if x["y"]==0],[x for x in rows if x["y"]==2]):
            for i,j in terms:
                x=reading(a["atoms"],i,j);y=reading(b["atoms"],i,j)
                if x==y:continue
                side=int(y<x)
                candidates.setdefault((i,j,x+y,side),(a["id"],b["id"]))
        by={}
        for t,witness in candidates.items():
            use=[r for r in rows if allowed(t,r["atoms"])]
            if not any(r["y"]==2 and r["cycle"]==cycle for r in use):continue
            hit=sum(r["y"]==2 for r in use);harm=sum(r["y"]==0 for r in use)
            if hit<=harm:continue
            key=tuple(r["id"] for r in use)
            if key in by:continue
            by[key]=t
            # An epistemic preference between competing effect accounts, not a task return.
            rank=((hit-harm)/(len(use)+3),hit,-int(t is not None),-len(goal[0]))
            p={"from":start,"to":goal,"test":t,"witness":witness,
               "support":[r["id"] for r in use if r["y"]==2],"opposed":[r["id"] for r in use if r["y"]==0],
               "observed":len(use),"cycle":cycle}
            choices.append((rank,p))
    return max(choices,key=lambda e:e[0])[1] if choices else None
