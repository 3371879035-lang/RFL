"""Post-run explanation: compare a predicted action advantage to the actual signed contrast.
No thresholds fitted or policies replaced. Training questions scored BEFORE their paid outcome."""
from collections import Counter,defaultdict
from math import sqrt
from review336 import R,rd,events,rel,save,Equations
import numpy as np
def add(bin,s,y):
    bin.update(n=1);bin["predicted_sum"]+=float(s);bin["realized_sum"]+=int(y)
    bin["strict_gains"]+=int(y==1);bin["strict_losses"]+=int(y==-1)
    bin["squared_error"]+=(s-y)**2
def push(rec,d,ys,sc):
    k,o,n=map(int,ys);sel=ys[d]
    for j,role in [(1,"O"),(2,"N")]:
        for tag in (["available/"+role,"selected/"+role] if d==j else ["available/"+role]):
            add(rec[tag],sc[j-1],rel(ys[j],k))
        if d==j:
            for tag in ("selected/all","selected/nonpositive" if sc[j-1]<=0 else "selected/positive"):
                add(rec[tag],sc[j-1],rel(sel,k))
                rec[tag]["both_rescued"]+=int(sel==3 and k!=3);rec[tag]["both_lost"]+=int(sel!=3 and k==3)
    role="KON"[d];v=rec["decision/"+role];v.update(n=1,rescued=int(k!=3 and sel==3),lost=int(k==3 and sel!=3),missed_available_rescue=int(k!=3 and sel!=3 and 3 in ys))
def main():
    hist=rd(R/"historic_pairs.json");result=defaultdict(lambda:defaultdict(Counter));lineage=[]
    for i in range(8):
        model=Equations(hist,i,dict(np.load(R/f"{i}_head.npz").items()))
        requests={};ans={};held={};outcomes={};loc=defaultdict(Counter)
        for q in events(R/f"{i}.jsonl.gz"):
            if q["event"]=="request":
                k=q["k"];pred={}
                for rr in set(q["bought"]["active"]+q["bought"]["uniform"]):
                    s=q["sites"][str(rr)]["site"];pred[rr]=model.choice(s,False)
                requests[k]=q,pred
            if q["event"]=="answer":ans[q["root"]]=q["KON"]
            if q["event"]=="update":
                req,pred=requests[q["k"]]
                for group,roots in req["bought"].items():
                    for r in roots:
                        a,sc=pred[r];push(result["practice_scored_before_answer/"+group],a,ans[r],sc)
                model.update([(req["sites"][str(r)]["site"],ans[r]) for r in req["roots"] if r in req["bought"]["active"]])
            if q.get("phase")=="held" and q["tag"]=="policy":
                if q["event"]=="choice" and q["arm"]=="active" and q["site"]:held[q["root"]]=q["site"]
                if q["event"]=="path" and q["arm"] in ("closed","veto","alt"):outcomes[q["root"],q["arm"]]=q["Z"]
        for rr,s in held.items():
            ys=[outcomes[rr,m] for m in ("veto","closed","alt")];a,sc=model.choice(s,False)
            assert a==s["d"] and np.allclose(sc,s["scores"]);push(result["held"],a,ys,sc);push(loc,a,ys,sc)
        lineage.append(dict(i=i,selected=loc["selected/all"]))
    for kind,rows in result.items():
        for row in rows.values():
            if "predicted_sum" in row:
                row["mean_prediction"]=row["predicted_sum"]/row["n"];row["mean_observed"]=row["realized_sum"]/row["n"]
    save(R/"forecast_error.json",dict(status="descriptive post-run diagnostic; no new rollout, no change to any evaluated policy",
        estimand="strict goal gains minus strict losses against the actually available original action; trades recorded as zero in this contrast",
        scopes=result,sources=lineage))
    for k,r in result.items():
        print(k,[(arm,r[arm]["n"],round(r[arm]["mean_prediction"],4),round(r[arm]["mean_observed"],4)) for arm in ("available/O","available/N","selected/O","selected/N","selected/all")])
if __name__=="__main__":main()
