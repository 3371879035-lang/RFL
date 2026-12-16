"""Why removing known counterexamples does not by itself select the right next scope."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent
P="practice_learning"


def plan(s):
    return tuple(s[0]),s[1]


def allows(h, x):
    if h is None:return True
    i,j,t,side=h
    return (2*(x[i]-(x[j] if j>=0 else 0))<=t)==bool(side)


def applies(h,x,actor):
    a=plan(actor["origin"])
    for r in actor["rules"]:
        if a==plan(r["from"]) and allows(r["test"],x):a=plan(r["to"])
    return h is not None and a==plan(h["from"]) and allows(h["test"],x)


def matching(p,history,cur):
    if p is None:return []
    s,t=plan(p["from"]),plan(p["to"])
    covered=[]
    for a in history:
        q=plan(a["from"]),plan(a["to"])
        if q not in ((s,t),(t,s)) or not applies(p,a["atoms"],cur):continue
        before,after=(a["before"],a["after"]) if q==(s,t) else (a["after"],a["before"])
        d=[int(v)-int(u) for u,v in zip(before,after,strict=True)]
        covered.append((a["id"],"harm" if -1 in d else "repair" if 1 in d else "same"))
    return covered


def examine():
    totals=Counter()
    kinds=defaultdict(Counter)
    for p in sorted((HERE/"run1/data").glob("*.gz")):
        with gzip.open(p,"rt",encoding="utf8") as f:z=json.load(f)
        h=[]
        for c in z["life"]:
            a,b=c["proposed"][P],c["without_whole"]
            if c["different"]:
                v=c["validation"];cur=c["before"][P]
                scope_only=a is not None and b is not None and (
                    plan(a["from"]),plan(a["to"]))==(plan(b["from"]),plan(b["to"]))
                tag="scope_only" if scope_only else "changes_the_pair"
                w=kinds[tag];w["panels"]+=1
                old_a=dict(matching(a,h,cur));old_b=dict(matching(b,h,cur))
                for name,pattern in (("harm","harm"),("repair","repair")):
                    one={k for k,q in old_a.items() if q==pattern}
                    two={k for k,q in old_b.items() if q==pattern}
                    w.update({name+"_covered_read_panels":int(bool(one)),
                              name+"_covered_blind_panels":int(bool(two)),
                              name+"_left_behind_read_panels":int(bool(two-one)),
                              name+"_left_behind_read_incidences":len(two-one)})
                pa=P+("/candidate" if a else "/before")
                pb=P+("/shadow" if b else "/before")
                dd=[p["results"] for p in v["played"]]
                g,l=0,0
                for q in dd:
                    d=[int(y)-int(x) for x,y in zip(q[pb]["req"],q[pa]["req"],strict=True)]
                    if -1 in d:l+=1
                    elif 1 in d:g+=1
                w.update(actual_repairs_vs_blind=g,actual_harms_vs_blind=l)
            h+=c["recorded_whole"][P]
    for q in kinds.values():totals.update(q)
    return dict(native_calls=0,counts=totals,by_change=kinds,
                meaning="Historical coverage is two executable plan outputs on stored observations, with outcomes from the actual earlier paired trial. Different ordered pair for the new draft gives no prediction of the earlier pair's effect. Later real task differences come from the stored full candidate and the same-data shadow, not from archived observations run twice.")


if __name__=="__main__":
    z=examine()
    with (HERE/"analysis1/scope_readback.json").open("x",encoding="utf8") as f:
        json.dump(z,f,indent=2,allow_nan=False)
    print(json.dumps(z,indent=2))
