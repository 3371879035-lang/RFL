"""Build a single persistent policy from opposed real evidence for exact relative continuations."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
V271=HERE.parent/"competing_scope_practice_v271"
sys.path.insert(0,str(V271))
from competition import schedule,select,capture_pilot,WholePractice,capture_pairs,choose,code,fit
from revision import CHASE_TERMS,allowed,dlt,plan,proposals,reading,strategy


def apply(r,a,x):
    if r is not None and a==plan(r["from"]) and allowed(r["test"],x):
        return plan(r["to"])
    return a


def fingerprint(r):
    if r is None:
        return None
    if r.get("kind")!="relative":
        return [r["from"],r["to"],r["test"]]
    return ["relative",fingerprint(r["default"]),fingerprint(r["other"]),
            [[v["pair"],v["test"]] for v in r["cases"]]]


class Policy:
    def __init__(self,root,macro,rules=()):
        self.root=root;self.origin=strategy(macro,True);self.rules=tuple(rules)
        self.id=root if not rules else hashlib.sha256(json.dumps(
            [root,[fingerprint(r) for r in rules]],separators=(",",":")).encode()).hexdigest()

    def at(self,x):
        p=self.origin
        for r in self.rules:
            if r.get("kind")!="relative":
                p=apply(r,p,x)
                continue
            d,o=(apply(r[k],p,x) for k in ("default","other"))
            g=next((v for v in r["cases"] if tuple(map(plan,v["pair"]))==(d,o)),None)
            p=o if g is not None and allowed(g["test"],x) else d
        return p

    def rewrite(self,r):
        return self if r is None else Policy(self.root,self.origin[0],(*self.rules,r))

    def state(self):
        return dict(id=self.id,root=self.root,origin=self.origin,rules=self.rules)


def preference(delta):
    return 2 if 1 in delta and -1 not in delta else 0 if -1 in delta and 1 not in delta else 1


def learn_case(q,rows,t):
    positives=[p for p in rows if p["y"]==2]
    halves=[p for p in rows if p["y"]==0]
    if not halves or not any(r["cycle"]==t for r in positives):
        return None
    terms=(*CHASE_TERMS,*((r["column"],-1) for r in proposals(rows,set(),4,False)))
    tested={}
    for neg,pos in product(halves,positives):
        for i,j in terms:
            a,b=reading(neg["atoms"],i,j),reading(pos["atoms"],i,j)
            if a!=b:
                tested.setdefault((i,j,a+b,int(b<a)),(neg["id"],pos["id"]))
    best=None
    for gate,witness in tested.items():
        yes,no=[],[]
        for r in rows:
            (yes if allowed(gate,r["atoms"]) else no).append(r)
        if not any(r["y"]==2 and r["cycle"]==t for r in yes):
            continue
        couple=sum(r["y"]-1 for r in yes)
        revert=sum(1-r["y"] for r in no)
        if couple<=0 or revert<=0:
            continue
        margins=couple/(len(yes)+3),revert/(len(no)+3)
        rank=(min(margins),couple+revert)
        if best is None or rank>best[0]:
            case=dict(pair=q,test=gate,witness=witness,
                      other_witness=[r["id"] for r in yes if r["y"]==2],
                      default_witness=[r["id"] for r in no if r["y"]==0],
                      fresh_other=[r["id"] for r in yes if r["y"]==2 and r["cycle"]==t],
                      rows=[dict(id=r["id"],cycle=r["cycle"],delta=r["delta"],side=allowed(gate,r["atoms"])) for r in rows],
                      margins=margins)
            best=(rank,case)
    return best[1] if best else None


def propose(current,primary,rival,nomination,actual_pilot,frame,archive,t):
    if rival is None:
        return None
    default,other=(primary,rival) if nomination=="primary" else (rival,primary)
    d=current.rewrite(default);o=current.rewrite(other)
    groups=defaultdict(list)
    for tr in actual_pilot:
        if tuple(tr["roles"])!=("primary","rival"):
            continue
        a,b=tr["runs"] if nomination=="primary" else tr["runs"][::-1]
        q=plan(a["chosen"]),plan(b["chosen"])
        x=frame[tr["task"]]["point"]["atoms"]
        assert q==(d.at(x),o.at(x)) and q[0]!=q[1]
        ef=dlt(a["req"],b["req"])
        groups[q].append(dict(id=f'trial/{t}/{tr["task"]}',cycle=t,atoms=x,delta=ef,y=preference(ef)))
    cases=[]
    for q,fresh in groups.items():
        if not any(x["y"]==2 for x in fresh):
            continue
        old=[{**r,"y":preference(r["delta"])} for r in archive.earlier(q,t)
             if (d.at(r["atoms"]),o.at(r["atoms"]))==q]
        w=learn_case(q,old+fresh,t)
        if w is not None:
            cases.append(w)
    return dict(kind="relative",default=default,other=other,cases=cases,cycle=t) if cases else None
