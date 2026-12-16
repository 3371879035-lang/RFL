"""Separate finding a useful continuation from merely finding a different one."""
from collections import Counter,defaultdict
import gzip
import json

from run_302 import HERE,write
from audit_296 import relation


def main():
    out=HERE/"diagnostic1"
    out.mkdir()
    assert json.loads((HERE/"audit_launch1/exit.json").read_bytes())["code"]==0
    m=json.loads((HERE/"run1/start.json").read_bytes())
    menus=Counter()
    prospective=defaultdict(Counter)
    credit=defaultdict(Counter)
    retained=[]
    for i,u in enumerate(m["prior"]):
        seed=m["contract"]["seed_start"]+i
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        prior={}
        whole={}
        again={}
        for e in z["events"]:
            if e["kind"]=="question":
                prior[e["case"]]=e
            elif e["kind"]=="observed":
                r=e["reply"]
                q=prior.pop(e["case"])
                base=r["follow_result"]
                masks=r["alternatives"]
                native=r["frame"]["base_action"]
                can_gain=any(relation(v,base)=="gain" for v in masks)
                menus["pairs"]+=1
                menus["a_nondestructive_gain_exists"]+=can_gain
                menus["no_ending_changes_for_any_action"]+=all(v==base for v in masks)
                menus["at_least_one_loss_or_trade"]+=any(base&~v for v in masks)
                for a,w in q["forecasts"].items():
                    action=w["action"]
                    v=base if action is None else masks[action]
                    d=prospective[a]
                    d[f"physical_menu_{relation(v,base)}"]+=1
                    if action is not None and action!=native:
                        d["would_change_at_question"]+=1
                        d["would_change_without_any_gain_in_menu"]+=not can_gain
            elif e["kind"]=="selection":
                d=whole if e["phase"]=="whole" else again
                d[e["arm"]]=e["decision"]
        for a,v in whole.items():
            if v["role"]!="new":
                continue
            p=v["profiles"]
            h=p.get("first_only",p["current"])
            n=p["new"]
            g=Counter(relation(a,b) for a,b in zip(n,h))
            label="dominates_first" if not (g["loss"] or g["trade"]) and g["gain"] else (
                "same_profile_as_first" if g["same"]==len(n) else "incomparable_or_worse")
            credit[a]["selected_"+label]+=1
            if again[a]["role"]=="current":
                credit[a]["retained_"+label]+=1
                retained.append(dict(seed=seed,arm=a,on_original_whole_panel=label,compare=g))
    result=dict(known_menus=menus,before_answer=prospective,selection_vs_first_only=credit,retained=retained,
                scope="A prediction compared against an already physically completed menu is not an extra act of the predictor. Whole retention compares to the actual V301 incumbent; panel equality with first-only is not proof that a second action improved it.")
    write(out/"known_opportunities.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
