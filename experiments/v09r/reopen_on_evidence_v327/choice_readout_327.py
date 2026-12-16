
"""At the first actual divergence, who just changed their mind? No new rollouts."""
from collections import Counter, defaultdict
import json

from run_327 import C, HERE, OUT, read, write
from review_327 import actual, judges, when_changed
from audit_296 import relation


def main():
    assert json.loads((OUT/"exit.json").read_bytes())["code"]==0
    counts=Counter()
    examples={}
    for seed in range(C["seed_start"],C["seed_start"]+C["life_count"]):
        rows=read(OUT/"data"/f"{seed}.json.gz")["events"]
        adopted,group=0,defaultdict(dict)
        for row in rows:
            if row["kind"]=="cycle":
                w,d=row["wave"],adopted
            elif row["kind"]=="adopt":
                adopted+=row["decision"]["role"]!="current"
            elif row.get("role") in ("held_learned","held_clock","held_even","held_one"):
                group[w,d,row["case"]][row["role"][5:]]=row
        for (w,d,r),bank in group.items():
            learned=bank["learned"]
            for mode in ("clock","even","one"):
                other=bank[mode]
                rel=relation(learned["result"],other["result"])
                f,g=(judges(z,d) for z in (learned,other))
                same_keep=bool(f and g and f[0]["at"]==g[0]["at"] and
                               not (f[0]["reserved"] or g[0]["reserved"]))
                if same_keep:
                    counts[f"{mode}_shared_initial_keep"]+=1
                t=when_changed(learned,other)
                if t is None:
                    counts[f"{mode}_identical_path"]+=1
                    continue
                counts[f"{mode}_different_path_{rel}"]+=1
                if same_keep:
                    a,b=(actual(z,d) for z in (learned,other))
                    i,j=(bool(q and q["at"]==t) for q in (a,b))
                    assert i or j
                    who="both" if i and j else "learned" if i else mode
                    k=f"{mode}_after_shared_keep_{who}_{rel}"
                    counts[k]+=1
                    v0,v1=(z["trace"][t] for z in (learned,other))
                    assert v0["at"]["x"]==v1["at"]["x"]
                    examples.setdefault(k,dict(seed=seed,wave=w,root=r,first_estimates=(f[0],g[0]),
                                                at=t,actions=(v0["at"]["action"],v1["at"]["action"]),
                                                now=v0["at"]["x"],previous=learned["trace"][t-1],
                                                learner=a,control=b,results=(learned["result"],other["result"]),
                                                steps=(len(learned["trace"]),len(other["trace"]))))
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])*C["held_each"]
    for mode in ("clock","even","one"):
        assert counts[f"{mode}_identical_path"]+sum(
            counts[f"{mode}_different_path_{r}"] for r in ("gain","loss","trade","same"))==n
    dst=HERE/"choice_readout.json"
    assert not dst.exists()
    write(dst,dict(held_roots=n,counts=counts,examples=examples,physical_rollouts=0))
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
