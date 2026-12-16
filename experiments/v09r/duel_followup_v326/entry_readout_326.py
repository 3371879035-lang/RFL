
"""Locate the untested temporal bottleneck on already executed candidate paths."""
from collections import Counter
import json

from run_326 import C, HERE, OUT, CHANGE_FOLLOW, DIRECT, KEEP, OBSERVE, decision, read, write


def main():
    analysis=json.loads((HERE/"analysis2/summary.json").read_bytes())["counts"]
    counts=Counter()
    examples={}
    for seed in range(C["seed_start"],C["seed_start"]+C["life_count"]):
        z=read(OUT/"data"/f"{seed}.json.gz")
        d=0
        for q in z["events"]:
            if q["kind"]=="cycle":
                depth=d
                w=q["wave"]
            elif q["kind"]=="adopt":
                d+=q["decision"]["role"]!="current"
            elif q.get("role")=="held_duel":
                e=decision(q,depth,"entry")
                t=decision(q,depth,"tail")
                if e is None:
                    counts["no_entry"]+=1
                elif e["program"]==DIRECT:
                    counts["direct_only"]+=1
                elif e["program"]==KEEP:
                    counts["entry_keep"]+=1
                    # At this specific realized path, the old gate consumes
                    # its one decision even though a later opportunity exists.
                    # These frames are observable, not proven useful replays.
                    later=[i for i,r in enumerate(q["route"]) if e["at"]<i<13 and r["free"]
                           and not any(a["reserved"] and a["layer"]<depth for a in r["decisions"])]
                    if later:
                        counts["entry_keep_later_reachable"]+=1
                        if q["result"]!=3:
                            counts["entry_keep_later_reachable_fail"]+=1
                            examples.setdefault("kept_then_failure",dict(
                                seed=seed,root=q["case"],wave=w,entry=e,later_ticks=later,
                                later_frames=[q["trace"][i]["at"]["x"] for i in later],outcome=q["result"]))
                    else:
                        counts["entry_keep_no_later"]+=1
                else:
                    assert e["program"] in (OBSERVE,CHANGE_FOLLOW)
                    counts["asks_tail"]+=1
                    if t is None:
                        counts["ended_before_tail"]+=1
                    elif t["opened"]:
                        counts["open"]+=1
                    else:
                        counts["occupied_tail"]+=1
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])*C["held_each"]
    assert sum(counts[k] for k in ("no_entry","direct_only","entry_keep","asks_tail"))==n
    assert sum(counts[k] for k in ("ended_before_tail","open","occupied_tail"))==counts["asks_tail"]
    assert counts["open"]==analysis["held_duel_opened"]
    path=HERE/"entry_readout.json"
    assert not path.exists()
    write(path,dict(roots=n,counts=counts,examples=examples,physical_rollouts=0))
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
