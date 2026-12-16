"""Report actual contexts where neither of two physically tried whole plans completed both goals."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent
counts=defaultdict(Counter)
for path in sorted((HERE/"run1/data").glob("*.json.gz")):
    with gzip.open(path,"rt",encoding="utf8") as f:
        z=json.load(f)
    for block in z["history"]:
        for mode,r in block["arms"].items():
            for e in r["review"]:
                if e["kind"]!="review_answer":
                    continue
                q=counts[mode]
                d=e["data"]
                c,p=d["live_result"],d["parent_result"]
                q["actual_pairs"]+=1
                q["both_incomplete"]+=c!=3 and p!=3
                q["only_retained_complete"]+=c==3 and p!=3
                q["only_parent_complete"]+=p==3 and c!=3
                q["both_complete"]+=c==3 and p==3
                if e["role"]=="failed":
                    assert c!=3
                    q["selected_after_failure"]+=1
                    q["selected_after_failure_parent_still_incomplete"]+=p!=3
for q in counts.values():
    assert q["actual_pairs"]==sum(q[k] for k in ("both_incomplete","only_retained_complete","only_parent_complete","both_complete"))
with (HERE/"analysis1/pair_limits.json").open("x",encoding="utf8",newline="\n") as f:
    json.dump(dict(note="Read-only description of actual matched practices; not results of untried third actions or a population estimate.",
                   results=counts),f,indent=2)
    f.write("\n")
print(json.dumps(counts,indent=2))
