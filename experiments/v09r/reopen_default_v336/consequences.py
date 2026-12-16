"""Locate the first irreversible observed goal loss; not a claim that this event is the sole cause."""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip
from review336 import save,events
HERE=Path(__file__).resolve().parent
def first(row,t):
    for step in row["trace"][t:]:
        if step["missed"] or step["damaged"]:
            return step["at"]["t"]-t,"both_same_step" if step["missed"] and step["damaged"] else "missed_deadline" if step["missed"] else "damage"
    assert any(row["trace"][-1]["remaining"])
    return row["trace"][-1]["at"]["t"]-t,"incomplete_at_horizon"
def main():
    out={};eg={}
    for label,folder,who in (("first_round",HERE/"run1","active"),("fresh_followup",HERE/"forecast_followup/run1","conditional")):
        keys=[("veto",who)] if label=="first_round" else [("veto",who),("raw",who)]
        sums=defaultdict(Counter);ex=[]
        for i in range(8):
            paths={};sites={}
            for q in events(folder/f"{i}.jsonl.gz"):
                if q.get("phase")!="held" or q.get("tag")!="policy":continue
                r,m=q["root"],q["arm"]
                if q["event"]=="path" and m in ("veto","raw",who):paths[r,m]=q
                if q["event"] in ("choice","choose") and m==who and q["site"]:sites[r]=q["site"]
            for r,s in sites.items():
                for left,right in keys:
                    a,b=paths[r,left],paths[r,right]
                    if (a["Z"]==3)==(b["Z"]==3):continue
                    improved=b["Z"]==3;bad=a if improved else b
                    dt,event=first(bad,s["t"]);name=left+"->"+right+("/rescued" if improved else "/lost")
                    z=sums[name];z["n"]+=1;z[event]+=1;z["at_edit" if dt==0 else "later"]+=1;z["lag_"+str(dt)]+=1
                    if len(ex)<12:ex.append(dict(i=i,root=r,t=s["t"],comparison=name,losing_branch_event=event,lag_in_steps=dt))
        out[label]=sums;eg[label]=ex
    save(HERE/"run1/first_consequence.json",dict(definition="First recorded irreversible missed/damaged flag on the branch that failed both-goal completion; if neither flag, unfinished at its terminal. Restricted to paired transitions into/out of both goals.",counts=out,examples=eg))
    print(json.dumps(out))
if __name__=="__main__":main()
