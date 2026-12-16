"""Separate a new suffix's effect from updated old conditions, without rerunning physics."""
from collections import Counter, defaultdict
import gzip
import json

from run_294 import HERE, write


def relation(new,old):
    if old & ~new:
        return "trade" if new & ~old else "lost"
    return "gain" if new!=old else "same"


def main():
    start=json.loads((HERE/"run1/start.json").read_bytes())
    audited=json.loads((HERE/"analysis1/summary.json").read_bytes())
    blocked=Counter()
    result={a:Counter() for a in ("open_uniform","open_feedback")}
    witness=[]
    for seed in audited["seeds"]:
        i=seed["seed"]
        shape=start["sources"][seed["history"]]["program"]
        a=shape["moves"][1]
        t=a["tick"]
        others={0,1,2,3}-{a["before"],a["after"]}
        with gzip.open(HERE/"run1/data"/f"{i}.json.gz","rt",encoding="utf8") as s:
            z=json.load(s)
        at={(q["arm"],q["role"],q["case"]):q for q in z["events"] if q["kind"]=="run"}
        for q in z["events"]:
            if q["kind"]!="comparison":
                continue
            trace=at["shared","challenge_head",q["case"]]["trace"]
            if q["state"]=="no_tail_opportunity":
                reason="old_slot_not_reached" if t>=len(trace) else "reached_but_wrong_old_incumbent"
                blocked[reason]+=1
            elif q["state"]=="no_common_live_missing_goal":
                h,j=q["trial"]["head"],q["trial"]["joint"]
                reason="common_goal_lost_before_slot" if (h|j)!=3 else "old_continuations_cover_goals_between_them"
                blocked[reason]+=1
        for arm,s in result.items():
            e=next(q for q in z["events"] if q["kind"]=="selection" and q["arm"]==arm and q["phase"]=="whole")
            kept=e["decision"]["role"]=="proposal"
            for (u,tag,r),q in at.items():
                if u!=arm or tag!="whole_proposal":
                    continue
                rev=at[u,"whole_revised",r]
                assert q["trace"][:t]==rev["trace"][:t]
                different=q["trace"]!=rev["trace"]
                if not different:
                    assert q["result"]==rev["result"]
                    continue
                assert q["trace"][t]["at"]["x"]==rev["trace"][t]["at"]["x"]
                assert q["trace"][t]["at"]["action"] in others and rev["trace"][t]["at"]["action"] not in others
                k=relation(q["result"],rev["result"])
                s[k]+=1
                s["added_paired_steps"]+=len(q["trace"])-len(rev["trace"])
                if kept:
                    s["kept_"+k]+=1
                    witness.append(dict(seed=i,arm=u,root=r,new=q["result"],revised_old=rev["result"],
                                        original=at[u,"whole_current",r]["result"],delta_steps=len(q["trace"])-len(rev["trace"]),
                                        action=q["trace"][t]["at"]["action"],earlier=rev["trace"][t]["at"]["action"]))
    stats=audited["stats"]
    assert blocked["old_slot_not_reached"]+blocked["reached_but_wrong_old_incumbent"]==stats["no_tail_opportunity"]
    assert blocked["common_goal_lost_before_slot"]+blocked["old_continuations_cover_goals_between_them"]==(
        stats["no_common_live_missing_goal"])
    for a,s in result.items():
        assert sum(s[k] for k in ("same","lost","gain","trade"))==audited["arms"][a]["whole_distinct_open_cases"]
    write(HERE/"analysis1/scope_effect.json",dict(blocked=blocked,action_effect=result,adopted_witnesses=witness))


if __name__=="__main__":
    main()
