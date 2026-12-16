"""Separate retaining old successes from genuine repairs, under each physically run whole policy."""
from collections import Counter,defaultdict
import json
from run_323 import C,MODES,OUT,read,move


def relation(y,x):
    return ("trade" if y&~x else "loss") if x&~y else "gain" if y&~x else "same"


def main():
    agg=Counter()
    for raw in sorted((OUT/"data").glob("*.json.gz")):
        z=read(raw)
        held=defaultdict(dict)
        depths={}
        adopted=0
        for e in z["events"]:
            if e["kind"]=="cycle":
                wave=e["wave"]
                depths[wave]=adopted
            elif e["kind"]=="adopt":
                r=e["decision"]
                adopted+=r["role"]!="current"
                if r["role"]=="targeted":
                    for p in ("coverage","diagonal","no_answer"):
                        agg[f"adopt_at_equal_{p}_goals"]+=r["profiles"][p]==r["profiles"]["targeted"]
                        agg[f"adopt_at_equal_{p}_goals_and_cost"]+=(r["profiles"][p]==r["profiles"]["targeted"]
                                                                  and r["steps"][p]==r["steps"]["targeted"])
            elif e.get("role","").startswith("held_"):
                held[wave,e["case"]][e["role"][5:]]=e
        for (w,c),r in held.items():
            base=r["current"]["result"]
            k="original_both" if base==3 else "original_missing"
            agg[k+"_n"]+=1
            for m in MODES:
                case=r[m]
                p=relation(case["result"],base)
                v=move(case,depths[w])
                agg[k+"_"+m+"_"+p]+=1
                agg[k+"_"+m+"_acted"]+=v is not None
                if p!="same":
                    assert v is not None
            if r["targeted"]["trace"]!=r["coverage"]["trace"]:
                a,b=(move(r[x],depths[w]) for x in ("targeted","coverage"))
                case=("both_actual_different" if a is not None and b is not None else
                      "targeted_act_only" if a is not None else "coverage_act_only")
                p=relation(r["targeted"]["result"],r["coverage"]["result"])
                agg[k+"_"+case+"_"+p]+=1
    assert agg["original_both_n"]+agg["original_missing_n"]==len(C["zones"])*C["held_each"]*len(C["worlds"])*C["life_count"]
    for m in MODES:
        for k in ("original_both","original_missing"):
            assert sum(agg[k+"_"+m+"_"+p] for p in ("gain","loss","trade","same"))==agg[k+"_n"]
    with (OUT.parent/"direction_readout.json").open("x",encoding="utf8") as f:
        json.dump(agg,f,indent=2)
    print(json.dumps(agg,indent=2),flush=True)


if __name__=="__main__":
    main()

