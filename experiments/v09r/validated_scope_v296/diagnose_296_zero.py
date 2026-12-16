"""Diagnostic: does evidence select better suppressions than dropping the same number blindly?"""
from collections import Counter,defaultdict
import gzip
import json

from run_296 import HERE,write


def label(y,x):
    if x&~y:
        return "trade" if y&~x else "loss"
    return "gain" if y!=x else "same"


def main():
    audited=json.loads((HERE/"analysis3/summary.json").read_bytes())
    arms=tuple(audited["arms"])
    actual={a:Counter() for a in arms}
    matched={a:Counter() for a in arms}
    for life in audited["seeds"]:
        i=life["seed"]
        with gzip.open(HERE/"run1/data"/f"{i}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        regions=defaultdict(lambda:defaultdict(dict))
        for e in z["events"]:
            if e.get("role") not in ("held_source_scope","held_basis","held_proposal"):
                continue
            case=e["case"]
            regions[(case-150000)//100][case][e["arm"],e["role"]]=e
        for bank in regions.values():
            choose_pool=Counter()
            stopped={a:Counter() for a in arms}
            for r in bank.values():
                src=r["shared","held_source_scope"]
                b=r["shared","held_basis"]
                if src["trace"]==b["trace"]:
                    continue
                how=label(b["result"],src["result"])
                choose_pool[how]+=1
                for a in arms:
                    if r[a,"held_proposal"]["trace"]==b["trace"]:
                        stopped[a][how]+=1
            if not choose_pool:
                continue
            n=sum(choose_pool.values())
            for a,observed in stopped.items():
                actual[a].update(observed)
                k=sum(observed.values())
                for change,total in choose_pool.items():
                    matched[a][change]+=k*total/n
    for a in arms:
        v=audited["held"][a]
        assert sum(actual[a].values())==v.get("suppress",0)
        for side in ("gain","loss","trade","same"):
            assert actual[a][side]==v.get("suppress_"+side,0)
    write(HERE/"analysis3/rate-matched.json",dict(actual=actual,
          expected_if_same_number_removed_uniformly=matched,
          scope="Read-only, stratified by life and held zone. Rates fixed after observing learning-induced edit suppressions. Outcomes are from separately completed source-scope and receiving-program runs; not another prospective arm. Replacements and enables excluded."))


if __name__=="__main__":
    main()
