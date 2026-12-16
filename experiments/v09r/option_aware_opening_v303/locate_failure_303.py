"""Locate failure in choosing the opening, the response or physical reachability."""
from collections import Counter,defaultdict
import gzip
import json

from run_303 import HERE,write
from audit_296 import relation


def main():
    target=HERE/"diagnostic1"
    target.mkdir()
    assert json.loads((HERE/"audit_launch2/exit.json").read_bytes())["code"]==0
    stats=defaultdict(Counter)
    solo_vs_joint=Counter()
    retained=defaultdict(Counter)
    for file in sorted((HERE/"run1/data").iterdir()):
        with gzip.open(file,"rt",encoding="utf8") as f:
            log=json.load(f)
        before,whole={},{}
        for e in log["events"]:
            if e["kind"]=="question":
                before[e["case"]]=e
            elif e["kind"]=="obtained_menu":
                m=e["menu"]
                data=m["branches"]
                baseline=data[m["opening"]["was"]]["ending"]
                endings=[q["reply"]["alternatives"] if q["reply"] else (q["ending"],) for q in data]
                can=[any(relation(y,baseline)=="gain" for y in q) for q in endings]
                acted={}
                for a,p in before.pop(e["case"])["before"].items():
                    k=p["action"]
                    x=data[k]
                    g=stats[a]
                    idx=0 if p["tail"]=="plan" else 1
                    chosen=e["excluded_root_evidence"]["selected"][k][idx] if p["continue_"] else None
                    y=x["ending"] if chosen is None else x["reply"]["alternatives"][chosen]
                    acted[a]=y
                    tag=relation(y,baseline)
                    g[tag]+=1
                    if tag=="gain":
                        continue
                    if not any(can):
                        reason="no_action_pair_could_gain_here"
                    elif not can[k]:
                        reason="opening_leaves_no_gain_but_another_exists"
                    else:
                        reason="opening_has_gain_but_actual_learned_tail_misses"
                    g[reason]+=1
                solo_vs_joint[relation(acted["joint_live"],acted["direct_live"])]+=1
            elif e["kind"]=="selection":
                a=e["arm"]
                p=e["decision"]
                if e["phase"]=="whole":
                    whole[a]=p
                elif p["role"]=="current" and whole[a]["role"]=="new":
                    q=whole[a]["profiles"]
                    anchor=q.get("first_only",q["current"])
                    f=Counter(relation(i,j) for i,j in zip(q["new"],anchor))
                    state=("same_profile_as_first" if f["same"]==len(anchor) else
                           "dominates_first" if f["gain"] and not (f["loss"] or f["trade"]) else "incomparable")
                    retained[a][state]+=1
        assert not before
    result=dict(prospective_frozen_choice_vs_ordinary=stats,joint_vs_direct_prospective=solo_vs_joint,
                retained_panel_vs_inherited_first=retained,
                scope="Before-receipt proposals read against an actually completed whole menu, not additional simulated deployments. Errors are partitioned only over these queried roots and this two-decision menu. Root excluding learned tail uses only earlier real data.")
    write(target/"missed_options.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
