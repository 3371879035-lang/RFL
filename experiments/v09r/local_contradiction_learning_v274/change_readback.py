"""Separate support for the added change from ordinary validation of the whole policy."""
from collections import Counter
from pathlib import Path
import gzip
import json

from local_head import LocalLearner,choose_side,nested,origins

HERE=Path(__file__).resolve().parent
M="local_revision"


def examine():
    totals=Counter();examples=[]
    parents=list(origins())
    for f in sorted((HERE/"run1/data").glob("*.json.gz")):
        with gzip.open(f,"rt",encoding="utf8") as h:z=json.load(h)
        # Use the original runtime's typed pair, not JSON list equality.
        a=LocalLearner(parents[z["source_index"]])
        receipts=a.rows[:];birth={}
        for c in z["life"]:
            p=c["practice"]["played"][M]
            for d in p:
                receipts.append(d["fact"]);g=d["new_hypotheses"]["opened"]
                if g:
                    for h in g["children"]:birth[json.dumps(h)]=len(receipts)
            h=c["draft"][M]["cut"]
            if h is not None and nested(h):
                before=receipts[birth[json.dumps(h)]:]
                parent=a.policy(h[1]);new=a.policy(h)
                tested=[]
                for r in before:
                    p,q=choose_side(h[1],r["atoms"]),choose_side(h,r["atoms"])
                    if p==q:continue
                    answer=0 if r["y"]==1 else 1 if q==(r["y"]==2) else -1
                    tested.append(dict(id=r["id"],delta=r["delta"],agrees=answer))
                v=c["validation"]
                paid={r["id"]:r for k in ("ordinary","searches") for r in v["capture"][k]}
                available={id for id,r in paid.items() if a.relevant(r) and parent.at(r["point"]["atoms"])!=new.at(r["point"]["atoms"])}
                chosen={r["task"] for r in v["played"]}
                dispute=available&chosen
                totals.update(nomination_rounds=1,reached_change_frames=len(available),tested_change_frames=len(dispute),
                              rounds_with_reached_change=int(bool(available)),rounds_testing_change=int(bool(dispute)),
                              omitted_change_frames=len(available-chosen),
                              superseding_with_no_measured_change=int(not dispute),
                              retest_signed_advantage=sum(q["agrees"] for q in tested),
                              retest_positive=sum(q["agrees"]==1 for q in tested),
                              retest_negative=sum(q["agrees"]==-1 for q in tested))
                examples.append(dict(seed=z["seed"],cycle=c["cycle"],rule=h,
                    prospectively_tested_increment=tested,
                    actual_frames_where_changed=sorted(available),
                    actual_confirmed_where_changed=sorted(dispute),
                    prefixes_only=sorted(available-chosen)))
            for d in c["validation"]["feedback"][M]:
                receipts.append(d["fact"]);g=d["new_hypotheses"]["opened"]
                if g:
                    for h in g["children"]:birth[json.dumps(h)]=len(receipts)
    return dict(native_calls=0,summary=totals,cases=examples,
                interpretation="Only when parent and child actually output different exact plans is this about the incremental change. A paid prefix that was not validated provides no terminal outcome. Signed prior counts group already actually observed post-birth D/O responses, not new simulation or an independent population estimate.")


if __name__=="__main__":
    z=examine()
    with (HERE/"analysis1/change_readback_normalized.json").open("x",encoding="utf8") as f:
        json.dump(z,f,indent=2,allow_nan=False)
    print(json.dumps(z,indent=2))
