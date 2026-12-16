"""Find scopes indistinguishable on receipts yet disagreeing on actual later public states."""
from collections import Counter
from itertools import product
from pathlib import Path
import gzip
import json

from compose_policy import Policy,CHASE_TERMS,allowed,plan,preference,proposals,reading
from revision import dlt

HERE=Path(__file__).resolve().parent
M="compose"


def candidates(case,truth):
    rows=[{**r,"atoms":truth[r["id"]]["atoms"],"y":preference(r["delta"])} for r in case["rows"]]
    terms=(*CHASE_TERMS,*((w["column"],-1) for w in proposals(rows,set(),4,False)))
    gates={}
    for a,b in product([r for r in rows if r["y"]==0],[r for r in rows if r["y"]==2]):
        for i,j in terms:
            u,v=reading(a["atoms"],i,j),reading(b["atoms"],i,j)
            if u==v:continue
            g=(i,j,u+v,int(v<u))
            if all(allowed(g,r["atoms"])==r["side"] for r in rows):
                gates[g]=None
    assert tuple(case["test"]) in gates
    return list(gates)


def examine():
    stats=Counter();ex=[]
    for f in sorted((HERE/"run1/data").glob("*.gz")):
        with gzip.open(f,"rt",encoding="utf8") as h:z=json.load(h)
        truth={}
        for c in z["life"]:
            for row in c["pilot_pairs"][M]:
                truth[row["id"]]=row
            if s:=c["compound"]:
                o=c["before"][M];p=Policy(o["root"],o["origin"][0],o["rules"])
                default,alt=p.rewrite(s["default"]),p.rewrite(s["other"])
                full=p.rewrite(s)
                tests={tuple(map(plan,q["pair"])):(q,candidates(q,truth)) for q in s["cases"]}
                stats.update(compiled_cases=len(tests),
                             cases_with_equivalent_other=sum(len(v)>1 for q,v in tests.values()))
                bounds=c["validation"];views={r["id"]:r["point"] for panel in bounds["capture"].values() for r in panel}
                for q in bounds["played"]:
                    x=views[q["task"]]
                    if not x:continue
                    a=x["atoms"];key=default.at(a),alt.at(a)
                    if key not in tests:continue
                    case,many=tests[key]
                    use=allowed(case["test"],a);assert full.at(a)==key[int(use)]
                    amb=[s for s in many if allowed(s,a)!=use]
                    e=q["results"];aa=e.get(M+"/uncombined",e[M+"/before"]);bb=e[M+"/candidate"]
                    d=dlt(aa["req"],bb["req"])
                    stats.update(disputed_relevant_actual_frames=1,predicted_switch=int(use),
                                 actual_extension_conflict=int(bool(amb)),actual_worse=int(-1 in d),
                                 worse_with_factual_equivalent_disagreement=int(bool(amb) and -1 in d))
                    if -1 in d or amb:
                        n=case["test"]
                        ex.append(dict(seed=z["seed"],cycle=c["cycle"],task=q["task"],pair=key,
                            chosen_cut=n,actual_cut_value=reading(a,n[0],n[1]),
                            witness_values=[dict(id=r["id"],value=reading(truth[r["id"]]["atoms"],n[0],n[1]),
                                                 delta=r["delta"]) for r in case["rows"]],
                            equivalent=len(many),alt_predicts_other=amb,does_switch=use,
                            actual=[aa["req"],bb["req"]],deltas=d))
            for row in c["whole_pairs"][M]:
                truth[row["id"]]=row
    return dict(native_calls=0,summary=stats,examples=ex,
                limitation="Candidate scopes share exactly the same partition of the actual proposal receipts. Disagreement is a readout on observed public frames, not execution of a third benefit. Only default and compiled full candidate have recorded physical consequences in validation.")


if __name__=="__main__":
    value=examine()
    with (HERE/"analysis1/alias_readback.json").open("x",encoding="utf8") as f:
        json.dump(value,f,indent=2,allow_nan=False)
    print(json.dumps(value["summary"],indent=2))
