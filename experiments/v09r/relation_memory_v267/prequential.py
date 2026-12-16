"""Measure historical comparison credibility on causal receipts before reading each new reply.

This is a predictive diagnostic on archived real executions, not active policy adoption.
"""
from collections import Counter,defaultdict
from math import exp,log
from pathlib import Path
import gzip,json
from memory import ARMS
from revision import plan,category,dlt

HERE=Path(__file__).resolve().parent

def counts(xs):
    z=[1,1,1]
    for x in xs:z[x]+=1
    return [c/sum(z) for c in z]

def encoded(event,start,goal,directed):
    if directed and plan(event["current"])!=start:return None
    responses={plan(o["strategy"]):o["run"]["req"] for o in event["grid"]}
    if start not in responses or goal not in responses:return None
    return category(dlt(responses[start],responses[goal]))

def probe(z,out):
    for arm in ARMS[:2]:
        history=[];odds=defaultdict(float)
        for cycle in z["life"]:
            for event in cycle["practice"][arm]:
                q=plan(event["current"])
                for alt in event["grid"][1:]:
                    p=plan(alt["strategy"]);key=(q,p)
                    a=[y for e in history if (y:=encoded(e,q,p,True)) is not None]
                    b=[y for e in history if (y:=encoded(e,q,p,False)) is not None]
                    # All same-order references are already included; never add a duplicate receipt.
                    w=1/(1+exp(-max(-50,min(50,odds[key]))))
                    pa,pb=counts(a),counts(b)
                    pm=[(1-w)*x+w*y for x,y in zip(pa,pb)]
                    observed=encoded(event,q,p,True)
                    c=out[arm][cycle["stage"]]
                    c.update(total=1,actual_repair=int(observed==2),extra_available=int(len(b)>len(a)))
                    if len(b)>len(a):
                        c.update(direct_loss=-log(pa[observed]),relations_loss=-log(pb[observed]),mixture_loss=-log(pm[observed]),
                                 average_weight_numerator=w)
                    odds[key]+=log(pb[observed])-log(pa[observed])
                history.append(event)

def main():
    tally={m:defaultdict(Counter) for m in ARMS[:2]}
    for p in sorted((HERE/"run1/data").glob("*.gz")):
        with gzip.open(p,"rt",encoding="utf8") as f:probe(json.load(f),tally)
    for a in tally.values():
        for b in a.values():
            k=b["extra_available"]
            if k:
                b["weight_mean"]=b["average_weight_numerator"]/k
                for w in ("direct","relations","mixture"):b[w+"_loss_per"]=b[w+"_loss"]/k
    with (HERE/"analysis1"/"predictive_diagnosis.json").open("x",encoding="utf8") as f:
        json.dump(dict(scope="Archived on-path directional comparisons, predicting each from strictly prior incident receipts. Candidate choices stay as originally measured.",
                       policy_writes=0,native_calls=0,stages=tally),f,indent=2)
    print(json.dumps(tally,indent=2))
if __name__=="__main__":main()
