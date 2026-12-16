
"""How often did actual linked evidence change a judgment rather than just exist?"""
from collections import Counter, defaultdict
import json

from run_329 import C, HERE, read, write
from run_wire1 import OUT, all_jobs, path
from review_327 import judges, relation, when_changed


def main():
    assert json.loads((OUT/"exit.json").read_bytes())["code"]==0
    counts=Counter()
    samples={}
    for i,k,*_ in all_jobs():
        raw=read(path(i,k))
        groups=defaultdict(dict)
        depth=0
        for row in raw["events"]:
            if row["kind"]=="cycle":
                d=depth
            elif row["kind"]=="adopt":
                depth+=row["decision"]["role"]!="current"
            elif row.get("role") in ("held_linked","held_flat"):
                groups[row["case"],d][row["role"][5:]]=row
        for (r,d),z in groups.items():
            a,b=z["linked"],z["flat"]
            diverge=when_changed(a,b)
            if diverge is None:
                counts["same_trajectory"]+=1
            else:
                counts["different_trajectory_"+relation(a["result"],b["result"])]+=1
            x={v["at"]:v for v in judges(a,d) if diverge is None or v["at"]<=diverge}
            y={v["at"]:v for v in judges(b,d) if diverge is None or v["at"]<=diverge}
            assert x.keys()==y.keys()
            for t,u in x.items():
                v=y[t]
                p,q=u["belief"],v["belief"]
                assert a["trace"][t]["at"]["x"]==b["trace"][t]["at"]["x"] and u["before"]==v["before"]
                counts["matched_decisions"]+=1
                counts["extra_eligible_on_chosen"]+=max(p["extra_roots"],q["extra_roots"])>0
                counts["multi_root_on_chosen"]+=p["extra_roots"]>1
                counts["weight_shift_on_chosen"]+=p["weight_shift"]>1e-12
                counts["changed_value"]+=abs(p["value"]-q["value"])>1e-12
                counts["changed_proposal"]+=p["proposal"]!=q["proposal"]
                counts["changed_action"]+=u["action"]!=v["action"]
                if u["action"]!=v["action"]:
                    assert t==diverge
                    rel=relation(a["result"],b["result"])
                    samples.setdefault(rel,dict(seed=k,root=r,tick=t,linked=u,flat=v,
                                                seen=a["trace"][t]["at"]["x"],
                                                result_pair=(a["result"],b["result"])))
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])*C["held_each"]
    assert counts["same_trajectory"]+counts["changed_action"]==n
    target=HERE/"transfer_readout.json"
    assert not target.exists()
    write(target,dict(counts=counts,examples=samples,physical_rollouts=0))
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
