"""Do already observed whole-policy counterexamples reach the next draft's scope?"""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent


def act(word):
    return tuple(word[0]),word[1]


def takes(test,x):
    if test is None:
        return True
    i,j,k,side=test
    return (2*(x[i]-(x[j] if j>=0 else 0))<=k)==bool(side)


def at(state,x):
    p=act(state["origin"])
    for r in state["rules"]:
        if p==act(r["from"]) and takes(r["test"],x):
            p=act(r["to"])
    return p


def examination():
    stats=defaultdict(Counter)
    examples=defaultdict(list)
    for f in sorted((HERE/"run1/data").glob("*.json.gz")):
        with gzip.open(f,"rt",encoding="utf8") as h:
            z=json.load(h)
        prior=defaultdict(lambda:defaultdict(list))
        for cycle in z["life"]:
            v=cycle["validation"];t=cycle["cycle"]
            if v is None:
                continue
            frames={r["id"]:r["point"]["atoms"] for panel in v["capture"].values() for r in panel if r["point"]}
            for m,q in cycle["proposals"].items():
                if q is None:
                    continue
                pair=act(q["from"]),act(q["to"])
                exposed=[fact for fact in prior[m][pair] if takes(q["test"],fact["atoms"])
                         and at(cycle["before"][m],fact["atoms"])==pair[0]]
                loss=[];repairs=[]
                for case in v["played"]:
                    a,b=(case["results"][m+k] for k in ("/before","/candidate"))
                    d=[int(y)-int(x) for x,y in zip(a["req"],b["req"],strict=True)]
                    if d!=[0,0]:
                        assert (act(a["chosen"]),act(b["chosen"]))==pair
                        fact=dict(cycle=t,task=case["task"],atoms=frames[case["task"]],
                                  test=q["test"],before=a["req"],after=b["req"])
                        (loss if -1 in d else repairs).append(fact)
                stats[m].update(drafts=1,with_harm=int(bool(loss)),overlap_old_harm=int(bool(exposed)),
                    overlap_and_new_harm=int(bool(exposed and loss)),
                    overlap_and_new_repair=int(bool(exposed and repairs)),
                    covered_old_case_incidences=len(exposed))
                if exposed and loss and len(examples[m])<10:
                    examples[m].append(dict(seed=z["seed"],cycle=t,pair=pair,
                        current_scope=q["test"],previous=exposed,actual_new_losses=loss,actual_new_repairs=repairs))
                prior[m][pair].extend(loss)
    return dict(native_calls=0,reference="Actual paired whole trials. Prior bad case is queried as an archived public state, not newly executed. Both the current behavior there and the later recipe must match the previously executed ordered programs. New harm and repair refer to actual new validation tasks, not the identical archived task.",
                totals=stats,examples=examples)


if __name__=="__main__":
    n=examination()
    with (HERE/"analysis1/whole_feedback.json").open("x",encoding="utf8") as f:
        json.dump(n,f,indent=2,allow_nan=False)
    print(json.dumps(n["totals"],indent=2))
