"""Find actual contrary relative effects with the exact same two executed plans."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent


def plan(a):
    return tuple(a[0]),a[1]


def effect(a,b):
    return [int(y)-int(x) for x,y in zip(a,b,strict=True)]


def examined():
    summary=defaultdict(Counter);examples=defaultdict(list)
    for f in sorted((HERE/"run1/data").glob("*.gz")):
        with gzip.open(f,"rt",encoding="utf8") as h:z=json.load(h)
        for c in z["life"]:
            if not c["pilot"]:continue
            frames={r["id"]:r["point"]["atoms"] for r in c["pilot"]["capture"]["searches"] if r["point"]}
            for m,x in c["pilot"]["jobs"].items():
                groups=defaultdict(list);deltas=[]
                for a in x["selected"]:
                    if a["roles"]!=["primary","rival"]:continue
                    u,v=a["runs"]
                    assert u["chosen"]==a["outputs"][0] and v["chosen"]==a["outputs"][1]
                    d=effect(u["req"],v["req"])
                    groups[plan(u["chosen"]),plan(v["chosen"])].append(
                        dict(task=a["task"],req=[u["req"],v["req"]],delta=d,atoms=frames[a["task"]]))
                    deltas.append(d)
                if not deltas:continue
                s=summary[m]
                s["disputed_panels"]+=1
                s["opposite_outcomes_across_panel"]+=int(any(1 in d for d in deltas) and any(-1 in d for d in deltas))
                flipped=[]
                for q,rows in groups.items():
                    a=[r for r in rows if 1 in r["delta"] and -1 not in r["delta"]]
                    b=[r for r in rows if -1 in r["delta"] and 1 not in r["delta"]]
                    if a and b:
                        flipped.append(dict(ordered_programs=q,prefer_rival=a,prefer_primary=b))
                        s.update(comparisons_with_flip=1,opposite_site_pairs=len(a)*len(b),
                                 same_coarse_pairs=sum(r["atoms"][:10]==t["atoms"][:10] for r,t in product(a,b)),
                                 same_all_public_pairs=sum(r["atoms"]==t["atoms"] for r,t in product(a,b)))
                s["opposite_outcomes_same_two_programs"]+=int(bool(flipped))
                if flipped:
                    examples[m].append(dict(seed=z["seed"],cycle=c["cycle"],tested=flipped,
                                            nominal=c["nomination"][m],kept=c["kept"][m]))
    return dict(native_calls=0,summary=summary,examples=examples,
                interpretation="Two already executed distinct contexts with the same two ordered executable programs, one at least one coordinate superior with none worse, the other the reverse. Conditions may describe an applicability difference; not a discovered cause. No proposed rule is accepted by this readback.")


if __name__=="__main__":
    z=examined()
    with (HERE/"analysis1/scope_evidence.json").open("x",encoding="utf8") as f:
        json.dump(z,f,indent=2,allow_nan=False)
    print(json.dumps(z["summary"],indent=2))
