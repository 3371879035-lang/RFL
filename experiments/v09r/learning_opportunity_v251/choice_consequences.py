"""Post hoc decomposition of the 32 REAL paired future choices, not a new arm."""
import gzip,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;groups={}
for path in sorted((P/"run1"/"captures").glob("*.json.gz")):
    with gzip.open(path,"rt",encoding="utf8") as f:d=json.load(f)
    if len(d["reps"][0]["branches"])!=2:continue
    prob=np.array(d["hidden"]["probabilities"])
    for label in ["learn","fixed"]:
        acc=groups.setdefault(label,dict(positions=0,different=0,different_but_same_probability=0,
                                         better=0,worse=0,real_success_diff=0,replicated_histories=0,by8=np.zeros((4,4))))
        for r in d["reps"]:
            g,b=[np.array(v[label]) for v in r["branches"]]
            diff=g//2!=b//2;dg=prob[b//2]-prob[g//2];dy=b%2-g%2
            for k,a in (("different",diff),("different_but_same_probability",diff&(dg==0)),("better",dg>0),
                        ("worse",dg<0),("real_success_diff",dy)):
                acc[k]+=int(a.sum())
            acc["positions"]+=32;acc["replicated_histories"]+=1
            acc["by8"]+=np.array([diff.reshape(4,8).sum(1),(dg>0).reshape(4,8).sum(1),
                                  (dg<0).reshape(4,8).sum(1),dy.reshape(4,8).sum(1)]).T
for v in groups.values():
    v["by8_per_replicated_history_diff_better_worse_rawgain"]=(v.pop("by8")/v["replicated_histories"]).tolist()
with (P/"analysis1"/"choice_consequences.json").open("x",encoding="utf8") as f:json.dump(groups,f,indent=2)
print(json.dumps(groups,indent=2))
