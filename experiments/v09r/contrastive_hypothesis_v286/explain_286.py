"""Separate predicting that an action matters from predicting how it matters."""
from collections import Counter, defaultdict
from math import log, fsum, isclose
from pathlib import Path
import gzip
import json

HERE = Path(__file__).resolve().parent


def explain(paths):
    totals = defaultdict(Counter)
    statements = {}
    for path in sorted(paths):
        with gzip.open(path,"rt",encoding="utf8") as f:
            life=json.load(f)
        for i,block in enumerate(life["history"]):
            for arm,s in block["arms"].items():
                who=json.dumps(s["draft"]["current"],sort_keys=True)
                prompts={}
                q=totals[arm]
                for e in s["events"]:
                    if e["kind"]=="ask" and e["prediction"] is not None:
                        prompts[e["case"]]=e["prediction"]
                    if e["kind"]!="answer" or e["score_increment"] is None:
                        continue
                    data=e["data"]
                    pred=prompts[data["case"]]
                    p,r,actual=pred["flat"],pred["split"],e["category"]
                    g=log(r[actual]/p[actual])
                    if actual==2:  # unchanged
                        occurrence,direction=g,0.
                    else:
                        occurrence=log((1-r[2])/(1-p[2]))
                        direction=log((r[actual]/(1-r[2]))/(p[actual]/(1-p[2])))
                    assert isclose(fsum((occurrence,direction)),g,rel_tol=1e-11,abs_tol=1e-15)
                    assert g==e["score_increment"]
                    v=data["visit"]
                    ident=(life["seed"],arm,who,(v["t"],v["action"],data["other"]),pred["version"])
                    t=statements.setdefault(ident,Counter())
                    for target in (q,t):
                        target["n"]+=1
                        target["changed"]+=actual!=2
                        target["occurrence_log"]+=occurrence
                        target["direction_log"]+=direction
                    t["state"]=e["version_state"]
                    t["registered_log"]=e["version_score"]
    for ident,x in statements.items():
        q=totals[ident[1]]
        if x["state"]=="supported":
            q["supported_from_both_sides"]+=1
            q["supported_but_direction_nonpositive"]+=x["direction_log"]<=0
            q["supported_but_never_saw_difference_after_nomination"]+=x["changed"]==0
    return totals


if __name__=="__main__":
    values=explain((HERE/"run1/data").glob("*.json.gz"))
    dest=HERE/"analysis2/effect_decomposition.json"
    with dest.open("x",encoding="utf8",newline="\n") as f:
        json.dump(dict(note="Post-run descriptive factorization of the same actual precommitted evidence. No new fits, policies, or simulator calls.",
                       measurements=values),f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(values,indent=2))
