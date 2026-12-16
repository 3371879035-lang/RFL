"""Replay a comparison only if both continuations were genuinely executed in that receipt.

This archive diagnosis never calls the environment or changes a deployed policy.
"""
from collections import Counter
from pathlib import Path
import gzip,json
from revision import plan,dlt,infer,category

HERE=Path(__file__).resolve().parent

def compare(receipt,start,goal):
    """A historical conditional example, not a new or current task label."""
    if start==goal:return None
    hit={plan(x["strategy"]):x for x in receipt["grid"]}
    if start not in hit or goal not in hit:return None
    ref,alt=hit[start],hit[goal]
    old=ref["run"]["req"];new=alt["run"]["req"];d=dlt(old,new)
    code=(f'{receipt["id"]}/{alt["cell"]}' if start==plan(receipt["current"]) else
          f'{receipt["id"]}/recorded/{ref["cell"]}-{alt["cell"]}')
    return dict(id=code,atoms=receipt["atoms"],cycle=receipt["cycle"],**{"from":start,"to":goal},
                source_policy=receipt["policy"],reference=start,anchor_reply=old,alternative_reply=new,
                delta=d,y=category(d),recorded_cells=[ref["cell"],alt["cell"]])

def pieces(p):
    return None if p is None else [p["from"],p["to"],p["test"]]
def standard(v):return json.loads(json.dumps(v))

def look(z):
    out=[];normal=[];past=[];last=None
    for t in z["life"]:
        cycle=t["cycle"];fresh=t["learned"]["current"];normal+=fresh
        hypothesis=t["hypothesis"]["current"]
        assert standard(infer(normal,cycle))==hypothesis
        relevant=set((plan(x["from"]),plan(x["to"])) for x in fresh if x["y"]==2)
        extra=[]
        for r in past:
            for a,b in sorted(relevant):
                if a==plan(r["current"]):continue
                u=compare(r,a,b)
                if u is not None:extra.append(u)
        combined=infer(normal+extra,cycle)
        changed=standard(pieces(combined))!=pieces(hypothesis)
        restoring=bool(t["kept"]["current"] and last and plan(hypothesis["to"])==plan(z["initial"]["origin"])
                       and plan(last["to"])==plan(hypothesis["from"]))
        if restoring or (extra and changed):
            out.append(dict(seed=z["seed"],cycle=cycle,restore_actually_kept=restoring,
                actual_proposal=hypothesis,with_recorded_comparisons=combined,readback_change=changed,
                older_signed_facts=extra))
        if t["kept"]["current"]:last=hypothesis
        past+=t["practice"]["current"]
    return out

def main():
    history=[]
    for p in sorted((HERE/"run1/data").glob("*.gz")):
        with gzip.open(p,"rt",encoding="utf8") as f:history+=look(json.load(f))
    stats=Counter(cases=len(history))
    for q in history:
        stats.update(changed=int(q["readback_change"]),restore=int(q["restore_actually_kept"]),
                     changed_restore=int(q["restore_actually_kept"] and q["readback_change"]))
    with (HERE/"analysis1"/"recorded_comparisons.json").open("x",encoding="utf8") as f:
        json.dump(dict(native_calls=0,scope="offline proposal diagnosis, not adopted trials",counts=stats,instances=history),
                  f,indent=2,allow_nan=False)
    print(json.dumps(stats))
if __name__=="__main__":main()
