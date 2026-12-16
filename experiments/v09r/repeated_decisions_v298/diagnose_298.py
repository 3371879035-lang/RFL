"""Diagnose whether common visible opportunities were prioritized on uncalibrated forecasts."""
from collections import Counter
import gzip
import json

from run_298 import HERE,write
from rfl_inquiry import legal_feedback


def motif(x):
    return tuple(x[k] for k in ("t","was","try_"))


def main():
    verified=json.loads((HERE/"analysis1/summary.json").read_bytes())
    arms=tuple(verified["arms"])
    views={a:Counter() for a in arms}
    for e in verified["seeds"]:
        seed=e["seed"]
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        asked={}
        seen={a:set() for a in arms}
        repeats={a:set() for a in arms}
        prospective=len(next(q["footprint"] for q in z["events"] if q["kind"]=="budget"))
        for q in z["events"]:
            k,a,r=q["kind"],q.get("arm"),q.get("case")
            if k=="inquiry":
                asked[a,r]=q
                whether=motif(q["context"]["key"])
                if q["family"]=="validate" and whether in seen[a]:
                    repeats[a].add(whether)
            elif k=="actual":
                t=asked[a,r]
                read=t["read"]
                s=views[a]
                if q["family"]=="seek" and q["sign"]==1:
                    seen[a].add(motif(q["evidence"]["context"]["key"]))
                no_data=not(read["from_roots"] or read["to_roots"])
                opts=legal_feedback(t["nominal"])
                mass=read["mass"]
                pred=mass[2]/sum(mass[j+1] for j in opts) if 1 in opts else 0.
                s["expected_positive_on_actual_queries"]+=pred
                s["actual_positive_on_actual_queries"]+=q["sign"]==1
                if q["family"]=="seek" and t["nominal"]==0 and no_data and read["backup_mean"]==0:
                    assert pred==.5
                    s["blank_no_preserved_goal"]+=1
                    s["blank_expected_positive"]+=pred
                    s["blank_actual_positive"]+=q["sign"]==1
                    s["blank_when_validation_available"]+=bool(read["roots_by_family"]["validate"])
                    if a=="reuse":
                        s["blank_expected_changed_other_decisions"]+=read["projected"]["switch"]*prospective
        for a,s in views.items():
            s["distinct_new_motifs"]+=len(seen[a])
            s["later_revisited_new_motifs"]+=len(repeats[a])
    for a,s in views.items():
        assert s["blank_no_preserved_goal"]==verified["arms"][a]["seeks_blank_at_quarter"]
        assert s["distinct_new_motifs"]==verified["arms"][a]["seek_gain"]
    write(HERE/"analysis1/probability_check.json",dict(by_arm=views,
          boundary="Descriptive calibration on the actual adaptively selected questions; no unasked sign is observed or inferred. Footprint choice rereads are decisions, not simulated task returns."))


if __name__=="__main__":
    main()
