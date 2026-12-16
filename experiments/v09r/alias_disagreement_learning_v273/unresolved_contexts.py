"""When available scope hypotheses cannot distinguish two actually opposed continuations."""
from collections import Counter,defaultdict
from pathlib import Path
import gzip
import json

from boundary import allowed

HERE=Path(__file__).resolve().parent


def review():
    summaries=defaultdict(Counter);examples=defaultdict(list)
    for f in sorted((HERE/"run1/data").glob("*.json.gz")):
        with gzip.open(f,"rt",encoding="utf8") as h:z=json.load(h)
        seen=defaultdict(list)
        for c in z["life"]:
            for m,p in c["practice"]["played"].items():
                for q in p:
                    row=q["fact"];h=[u[0] for u in q["before"]]
                    sig=[allowed(w,row["atoms"]) for w in h]
                    prior=[(layout,r) for layout,r in seen[m] if {r["y"],row["y"]}=={0,2}
                           and all(allowed(w,r["atoms"])==s for w,s in zip(h,sig,strict=True))]
                    same=[r for layout,r in prior if c["layout"]==layout]
                    if prior:
                        summaries[m].update(later_probes_with_opposed_same_signature=1,
                            opposed_same_signature_pairs=len(prior),also_within_layout=int(bool(same)),
                            within_layout_pairs=len(same),
                            identical_full_public_pairs=sum(r["atoms"]==row["atoms"] for layout,r in prior),
                            identical_old_ten_pairs=sum(r["atoms"][:10]==row["atoms"][:10] for layout,r in prior),
                            current_family_agrees_here=int(len(set(sig))==1))
                        if len(examples[m])<12:
                            examples[m].append(dict(seed=z["seed"],origin=z["origin"]["seed"],cycle=c["cycle"],
                                layout=c["layout"],later=row,prior=[dict(layout=lay,row=r) for lay,r in prior],
                                identical_outputs=sig,preexisting_cuts=h))
                    seen[m].append((c["layout"],row))
    return dict(native_calls=0,counts=summaries,examples=examples,
                meaning="Each pair is within the same new life and exact physically executed D/O. At the later question's known set of cuts, every cut outputs the same on both receipts, yet empirical dominance reverses. Not proof of identical states or of layout causing the effect; earlier and later were separate real probe worlds. Counts are not independent samples.")


if __name__=="__main__":
    q=review()
    with (HERE/"analysis1/unresolved_contexts.json").open("x",encoding="utf8") as f:
        json.dump(q,f,indent=2,allow_nan=False)
    print(json.dumps(q["counts"],indent=2))
