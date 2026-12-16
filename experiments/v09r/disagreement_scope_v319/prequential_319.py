"""Score the actual requested outcome under explanations before its answer was known."""
from collections import Counter,defaultdict
from math import exp,log

from run_319 import C,HERE,OUT,ARMS,ScopeReader,effect,jobs,read,recover,tested,write
from run_318 import Effect
from rfl_recurrence import subset_value


def actual(e):
    return Effect(e["root"],tuple(e["frame"]),e["action"],e["before"],e["after"])


def predictions(model,x,b):
    h=model.hypotheses(x,b)
    ps=[e.read(x) for e in h]
    high=max(e.score for e in h)
    w=[exp(e.score-high) for e in h]
    return ps[0],tuple(sum(a*p[k] for a,p in zip(w,ps,strict=True))/sum(w) for k in range(3))


def main():
    total=defaultdict(Counter)
    cases={}
    for i,s,*args in jobs():
        _,anchor,_,_,_,support,_=recover(i,*args)
        depth=len(anchor.layers)
        models={m:ScopeReader(support) for m in ARMS}
        a=read(OUT/"data"/f"{s}.json.gz")
        for e in a["events"]:
            t=e["kind"]
            r=e.get("role")
            if t=="cycle":
                bases={}
                w=e["wave"]
            elif r=="dev_base":
                bases[e["case"]]=e
            elif r=="dev_old":
                v=tested(bases[e["case"]],e,depth)
                if v:
                    for m in ARMS:
                        models[m].add(effect(*v))
            elif t=="seed_answer":
                f=actual(e["fact"])
                for m in ARMS:
                    models[m].add(f)
            elif t=="question":
                q=e
                m=e["arm"]
                f=e["case"]
                x=(*f["frame"],*f["process"])
                a0,a1=predictions(models[m],x,q["action"])
                assert abs(a1[2]-a1[0]-q["read"]["value"])<1e-12
            elif t=="answer":
                f=actual(e["fact"])
                y=1+subset_value(f.before,f.after)
                signs=q["read"]["signs"]
                split=any(signs) and not all(signs)
                for k in (m,m+("_disagreement" if split else "_no_disagreement")):
                    x=total[k]
                    x["cases"]+=1
                    x["nll_pooled"]-=log(a0[y])
                    x["nll_scoped"]-=log(a1[y])
                    x["scoped_predicts_better"]+=a1[y]>a0[y]
                    x["scoped_predicts_worse"]+=a1[y]<a0[y]
                    x["pooled_positive_but_loss"]+=a0[2]>a0[0] and y==0
                    x["scoped_positive_but_loss"]+=a1[2]>a1[0] and y==0
                if split and m=="active" and abs(a1[y]-a0[y])>.2:
                    which="improved" if a1[y]>a0[y] else "degraded"
                    cases.setdefault(which,dict(seed=s,wave=w,root=f.root,action=f.action,
                                               outcome=y-1,pooled=a0,scoped=a1))
                models[m].add(f)
            elif t=="adopt" and e["decision"]["role"]!="current":
                depth+=1
                models={m:ScopeReader(()) for m in ARMS}
    for x in total.values():
        x["mean_nll_pooled"]=x["nll_pooled"]/x["cases"]
        x["mean_nll_scoped"]=x["nll_scoped"]/x["cases"]
    write(HERE/"analysis2/prequential.json",dict(arms=total,examples=cases))


if __name__=="__main__":
    main()
