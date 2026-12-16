
"""Separate learned probabilities, chosen actions, and their paid downstream effects."""
from collections import Counter, defaultdict
import json
from math import fsum

from run_327 import C, HERE, OUT, read, write
from review_327 import actual, judges, when_changed
from audit_296 import relation


def main():
    assert json.loads((HERE/"choice1/exit.json").read_bytes())["code"]==0
    counts=Counter()
    magnitudes=[]
    predicted=[]
    observations=[]
    ex={}
    for seed in range(C["seed_start"],C["seed_start"]+C["life_count"]):
        stream=read(OUT/"data"/f"{seed}.json.gz")["events"]
        found=defaultdict(dict)
        depth=0
        for z in stream:
            if z["kind"]=="cycle":
                d,w=depth,z["wave"]
            elif z["kind"]=="adopt":
                depth+=z["decision"]["role"]!="current"
            elif z.get("role") in ("held_learned","held_even","held_one"):
                found[w,d,z["case"]][z["role"][5:]]=z
        for (w,d,r),m in found.items():
            a,b,h=m["learned"],m["even"],m["one"]
            assert when_changed(a,b) is None
            ua,ub=judges(a,d),judges(b,d)
            assert len(ua)==len(ub)
            for x,y in zip(ua,ub,strict=True):
                assert x["at"]==y["at"] and x["before"]==y["before"] and x["action"]==y["action"]
                b0,c0,f0,trust,_=x["belief"]
                b1,c1,f1,_,_=y["belief"]
                counts["decision_sites"]+=1
                counts["selected_candidate_with_unequal_trust"]+=abs(trust-.5)>1e-12
                counts["different_best_candidate"]+=b0!=b1
                mv=(1-trust)*c0+trust*f0
                even=.5*(c1+f1)
                counts["different_best_value"]+=abs(mv-even)>1e-12
                magnitudes.append(abs(mv-even))
                if b0!=b1:
                    ex.setdefault("different_suggestion_same_acts",dict(seed=seed,root=r,wave=w,learned=x,even=y))
            q=actual(a,d)
            if q and q["at"]>q["origin"]:
                b0,c0,f0,trust,n=q["belief"]
                assert q["action"]==b0
                expect=(1-trust)*c0+trust*f0
                assert expect>0
                rel=relation(a["result"],h["result"])
                counts["reopened_"+rel]+=1
                counts["reopened_both_models_positive"]+=c0>1e-12 and f0>1e-12
                counts["reopened_heads_opposite_sign"]+=(c0>1e-12)!=(f0>1e-12)
                counts["reopened_truth_supported_root_count"]+=n
                predicted.append(expect)
                observations.append(1 if rel=="gain" else 0 if rel=="same" else -1)
    diff=len(magnitudes)
    n=len(predicted)
    path=HERE/"belief_readout.json"
    assert not path.exists()
    data=dict(counts=counts,mean_abs_value_shift=fsum(magnitudes)/diff if diff else None,
              max_abs_value_shift=max(magnitudes,default=None),
              selected_reopen_predicted_advantage=fsum(predicted)/n if n else None,
              selected_reopen_observed_advantage=fsum(observations)/n if n else None,
              examples=ex,physical_rollouts=0)
    write(path,data)
    print(data["counts"],data["selected_reopen_predicted_advantage"],
          data["selected_reopen_observed_advantage"],flush=True)


if __name__=="__main__":
    main()
