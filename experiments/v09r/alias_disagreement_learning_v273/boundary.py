"""Finite evidence-equivalent scopes, experimental selection, and revised full policy."""
from collections import defaultdict
from itertools import product
from math import exp,lgamma,log
from pathlib import Path
import gzip,json,sys

HERE=Path(__file__).resolve().parent
V272=HERE.parent/"conditional_compose_practice_v272"
sys.path.insert(0,str(V272))
from compose_policy import Policy,CHASE_TERMS,allowed,dlt,learn_case,plan,preference,proposals,reading


def cut(g):
    i,j,k,b=g
    return i,j,2*(k//2),b


def equivalences(rows,witness,original):
    terms=(*CHASE_TERMS,*((d["column"],-1) for d in proposals(rows,set(),4,False)))
    found={cut(original):None}
    for a,b in product([r for r in rows if r["y"]==0],[r for r in rows if r["y"]==2]):
        for i,j in terms:
            u,v=reading(a["atoms"],i,j),reading(b["atoms"],i,j)
            if u==v:continue
            g=cut((i,j,u+v,int(v<u)))
            if all(allowed(g,r["atoms"])==side for r,side in zip(rows,witness,strict=True)):
                found[g]=None
    return list(found)


def origins():
    for p in sorted((V272/"run1/data").glob("*.json.gz")):
        with gzip.open(p,"rt",encoding="utf8") as f:z=json.load(f)
        actual={}
        for c in z["life"]:
            t=c["cycle"]
            actual.update((r["id"],r) for r in c["pilot_pairs"]["compose"])
            if s:=c["compound"]:
                assert len(s["cases"])==1
                case=s["cases"][0]
                q=tuple(map(plan,case["pair"]));rows=[]
                for r in case["rows"]:
                    raw=actual[r["id"]]
                    pair=plan(raw["from"]),plan(raw["to"])
                    assert pair in (q,q[::-1]) and raw["cycle"]==r["cycle"]<=t
                    d=dlt(raw["before"],raw["after"])
                    assert r["delta"]==(d if pair==q else [-x for x in d])
                    original=r["id"]
                    rows.append(dict(id=original,cycle=r["cycle"]-t-1,atoms=raw["atoms"],
                                     delta=r["delta"],y=preference(r["delta"])))
                h=equivalences(rows,[r["side"] for r in case["rows"]],case["test"])
                yield dict(seed=z["seed"],cycle=t,layout="shift" if c["layout"]=="shift" else "old",
                           source=z["source"],style=z["style"],macro=z["macro"],scope=z["scope"],
                           original_rule=z["original_rule"],before=c["before"]["compose"],structure=s,
                           pair=q,columns=h,rows=rows)
            actual.update((r["id"],r) for r in c["whole_pairs"]["compose"])


def ent(p):
    return -sum(x*log(x) for x in p if x)


def survey(cells):
    return sum(lgamma(v+1) for v in cells)+lgamma(3)-lgamma(sum(cells)+3)


class Learner:
    def __init__(self,origin):
        self.base=Policy(origin["before"]["root"],origin["macro"],origin["before"]["rules"])
        assert self.base.id==origin["before"]["id"]
        self.structure=origin["structure"];self.pair=origin["pair"]
        self.D=self.base.rewrite(self.structure["default"])
        self.O=self.base.rewrite(self.structure["other"])
        self.original=self.base.rewrite(self.structure)
        self.cuts=origin["columns"][:];self.rows=origin["rows"][:]

    def relevant(self,raw):
        return raw["point"] is not None and self.pair==self.outputs(raw["point"]["atoms"])

    def outputs(self,x):
        return self.D.at(x),self.O.at(x)

    def table(self):
        m=[]
        for h in self.cuts:
            n=[[0,0,0],[0,0,0]]
            for r in self.rows:
                n[int(allowed(h,r["atoms"]))][r["y"]]+=1
            m.append((h,n,sum(survey(s) for s in n)))
        high=max(q for _,__,q in m)
        total=sum(exp(q-high) for _,__,q in m)
        return [(h,n,q,exp(q-high)/total) for h,n,q in m]

    def nominate(self,x,table):
        sides=[0.,0.];preds=[[0.,0.,0.],[0.,0.,0.]]
        for h,n,_,w in table:
            s=int(allowed(h,x));sides[s]+=w
            mean=[(v+1)/(sum(n[s])+3) for v in n[s]]
            for k,v in enumerate(mean):
                preds[s][k]+=w*v
        marginal=[v+w for v,w in zip(*preds,strict=True)]
        info=ent(marginal)-sum(v*ent([a/v for a in p]) for v,p in zip(sides,preds,strict=True) if v)
        return dict(mi=max(0.,info),other_mass=sides[1],prediction=marginal)

    def ask(self,ready,active):
        tab=self.table()
        v=[self.nominate(r["point"]["atoms"],tab) for r in ready]
        choice=max(range(len(ready)),key=lambda i:round(v[i]["mi"],12)) if active else 0
        return choice,v

    def note(self,id,cycle,raw,true_D,true_O):
        x=raw["point"]["atoms"]
        assert self.outputs(x)==self.pair
        d=dlt(true_D,true_O)
        row=dict(id=id,cycle=cycle,atoms=x,delta=d,y=preference(d))
        self.rows.append(row)
        return row

    def draft(self,cycle):
        good=[(h,q) for h,n,q,_ in self.table() if n[0][0]>n[0][2] and n[1][2]>n[1][0]]
        if good:
            h,_=max(good,key=lambda x:round(x[1],12))
            return h,"relative family"
        case=learn_case(self.pair,self.rows,cycle)
        if case is not None:
            h=cut(case["test"])
            if h not in self.cuts:self.cuts.append(h)
            return h,"new from paired evidence"
        return None,"uncombined candidate"

    def policy(self,h):
        if h is None:return self.D
        if h==cut(self.structure["cases"][0]["test"]):return self.original
        return self.base.rewrite({**self.structure,"cases":[dict(pair=self.pair,test=h)]})
