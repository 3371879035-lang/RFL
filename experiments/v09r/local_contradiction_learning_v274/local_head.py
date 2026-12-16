"""Extend the proposal grammar when real opposite outcomes share all current readings."""
from math import exp,log
from pathlib import Path
import hashlib,json,sys

HERE=Path(__file__).resolve().parent
V273=HERE.parent/"alias_disagreement_learning_v273"
sys.path.insert(0,str(V273))
from boundary import Learner,origins,cut,survey,ent,allowed,plan,reading,proposals,learn_case,CHASE_TERMS


def nested(h):
    return h[0]=="local"


def choose_side(h,x):
    if not nested(h):return allowed(h,x)
    _,parent,branch,gate=h
    q=choose_side(parent,x)
    return allowed(gate,x) if q==branch else q


class LocalPolicy:
    def __init__(self,agent,h):
        self.D=agent.D;self.O=agent.O;self.pair=agent.pair;self.h=h
        self.root=agent.base.root;self.origin=agent.base.origin
        self.id=hashlib.sha256(json.dumps(["local-scope-v1",self.D.id,self.O.id,self.pair,h],separators=(",",":")).encode()).hexdigest()

    def at(self,x):
        a,b=self.D.at(x),self.O.at(x)
        return b if (a,b)==self.pair and choose_side(self.h,x) else a

    def state(self):
        return dict(kind="local-scope",id=self.id,root=self.root,origin=self.origin,
                    D=self.D.state(),O=self.O.state(),pair=self.pair,rule=self.h)


class LocalLearner(Learner):
    def __init__(self,origin):
        super().__init__(origin)
        self.adjust={}
        self.birth={}
        self.support={}

    def cells(self,h):
        n=[[0,0,0],[0,0,0]]
        for r in self.rows:n[int(choose_side(h,r["atoms"]))][r["y"]]+=1
        return n

    def table(self):
        rows=[]
        for h in self.cuts:
            n=self.cells(h)
            score=sum(survey(v) for v in n)+self.adjust.get(h,0.)
            rows.append((h,n,score))
        high=max(q for _,__,q in rows)
        total=sum(exp(q-high) for _,__,q in rows)
        return [(h,n,q,exp(q-high)/total) for h,n,q in rows]

    def nominate(self,x,table):
        sides=[0.,0.];preds=[[0.,0.,0.],[0.,0.,0.]]
        for h,n,_,w in table:
            s=int(choose_side(h,x));sides[s]+=w
            mean=[(v+1)/(sum(n[s])+3) for v in n[s]]
            for k,v in enumerate(mean):preds[s][k]+=w*v
        marginal=[a+b for a,b in zip(*preds,strict=True)]
        info=ent(marginal)-sum(v*ent([a/v for a in p]) for v,p in zip(sides,preds,strict=True) if v)
        return dict(mi=max(0.,info),other_mass=sides[1],prediction=marginal)

    def backed(self,h):
        return not nested(h) or h in self.support

    def draft(self,cycle):
        good=[(h,n,q) for h,n,q,_ in self.table() if self.backed(h) and n[0][0]>n[0][2] and n[1][2]>n[1][0]]
        if good:
            h,_,_=max(good,key=lambda p:round(p[2],12))
            return h,"local evidence" if nested(h) else "relative family"
        case=learn_case(self.pair,self.rows,cycle)
        if case is not None:
            h=cut(case["test"])
            if h not in self.cuts:self.cuts.append(h)
            return h,"new from paired evidence"
        return None,"uncombined candidate"

    def policy(self,h):
        if h is not None and nested(h):return LocalPolicy(self,h)
        return super().policy(h)

    def respond(self,row):
        signal=row["y"]
        result=dict(new_support=[],opened=None)
        if signal==1:
            return result
        x=row["atoms"];win=signal==2
        for h,parent in self.birth.items():
            if h not in self.support and choose_side(h,x)==win and choose_side(parent,x)!=win:
                self.support[h]=row["id"]
                result["new_support"].append(h)

        current=[choose_side(h,x) for h in self.cuts]
        old=next((r for r in reversed(self.rows[:-1]) if {signal,r["y"]}=={0,2}
                  and all(choose_side(h,r["atoms"])==p for h,p in zip(self.cuts,current,strict=True))),None)
        if old is None:return result
        tab=self.table()
        eligible=[a for a in tab if self.backed(a[0])]
        coherent=[a for a in eligible if a[1][0][0]>a[1][0][2] and a[1][1][2]>a[1][1][0]]
        parent,_,score,_=max(coherent or eligible,key=lambda a:round(a[2],12))
        b=choose_side(parent,x)
        minus,plus=(old,row) if win else (row,old)
        fields=(*CHASE_TERMS,*((p["column"],-1) for p in proposals([minus,plus],set(),4,False)))
        found={}
        for i,j in fields:
            a,c=reading(minus["atoms"],i,j),reading(plus["atoms"],i,j)
            if a==c:continue
            g=("local",parent,b,cut((i,j,a+c,int(c<a))))
            if g not in self.cuts:found[g]=None
        heads=list(found)
        if not heads:return result
        portion=log(1+len(heads))
        self.adjust[parent]=self.adjust.get(parent,0.)-portion
        for h in heads:
            self.adjust[h]=score-portion-sum(survey(v) for v in self.cells(h))
            self.birth[h]=parent
            self.cuts.append(h)
        result["opened"]=dict(pair=[minus["id"],plus["id"]],parent=parent,
                              old_options_still_supported=bool(coherent),children=heads,
                              same_old_outputs=current)
        return result


def receive(agent,id,cycle,raw,results):
    row=agent.note(id,cycle,raw,*results)
    return row,agent.respond(row) if isinstance(agent,LocalLearner) else {"new_support":[],"opened":None}
