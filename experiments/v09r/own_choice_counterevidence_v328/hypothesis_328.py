
"""Which alternate explanation survived the already paid trials? No counterfactual fills."""
from collections import Counter
import json

from run_328 import ARMS, C, HERE, OUT, read, write
from review_328 import relation


def direction(new, old):
    r=relation(new,old)
    return 1 if r=="gain" else 0 if r=="same" else -1


def sign(x):
    return (x>0)-(x<0)


def main():
    assert json.loads((OUT/"exit.json").read_bytes())["code"]==0
    c=Counter()
    ex={}
    for seed in range(C["seed_start"],C["seed_start"]+C["life_count"]):
        archive=read(OUT/"data"/f"{seed}.json.gz")["events"]
        queries={}
        replies={}
        for n in archive:
            k=n["kind"]
            if k=="question":
                queries[n["root"]]=n
            elif k=="answer":
                root=n["record"]["q"]["frame"]["now"]["root"]
                replies[root,n["arm"],n["axis"]]=n["record"]
        for root,q in queries.items():
            o=q["original"]
            t0=o["q"]["frame"]["now"]["tick"]
            d0=direction(o["changed"],o["native"])
            for arm in ARMS:
                yes={}
                actual={}
                for axis,r in q["chosen"][arm].items():
                    if r is None:
                        continue
                    see=replies[root,arm,axis]
                    assert r["q"]==see["q"]
                    qnew=see["q"]
                    b=see["changed"]
                    t=qnew["frame"]["now"]["tick"]
                    d=direction(b,o["native"])
                    improve=relation(b,o["changed"])=="gain"
                    retains=not (o["native"]&~b)
                    yes[axis]=improve and retains
                    actual[axis]=see
                    c[f"{arm}_{axis}_repairs_without_losing_original"]+=yes[axis]
                    if axis=="time":
                        early=t<t0
                        c[f"{arm}_time_{'earlier' if early else 'later'}"]+=1
                        c[f"{arm}_time_{'earlier' if early else 'later'}_repairs"]+=yes[axis]
                    if r["judgment"]["reversal"]:
                        cond=sign(d-d0)
                        clock=sign(r["judgment"]["plain"])
                        live=sign(r["judgment"]["corrected"])
                        assert clock*live==-1
                        side="no_contrast" if cond==0 else "corrected" if cond==live else "plain"
                        c[f"{arm}_{axis}_observed_reversal_{side}"]+=1
                if "time" in yes:
                    kind=("both" if yes["action"] and yes["time"] else "action_only" if yes["action"]
                          else "time_only" if yes["time"] else "neither")
                    key=f"{arm}_both_tested_{kind}"
                    c[key]+=1
                    ex.setdefault(key,dict(seed=seed,root=root,original=o,actual=actual))
                else:
                    c[f"{arm}_action_only_available"]+=1
    loc=HERE/"hypothesis_readout.json"
    assert not loc.exists()
    write(loc,dict(counts=c,examples=ex,physical_rollouts=0,
                   scope="Only two paid alternatives on actually selected failures; no rule that other alternatives fail."))
    print(dict(c),flush=True)


if __name__=="__main__":
    main()
