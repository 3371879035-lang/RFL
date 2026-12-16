"""Read delivery versus conjecture on actual, disjoint held journeys."""
from collections import Counter,defaultdict
import json

from run_321 import OUT,read,hit
from rfl_recurrence import subset_value


def main():
    folder=OUT.parent/"analysis1"
    audited=json.loads((folder/"summary.json").read_bytes())["counts"]
    counts=Counter()
    availability=Counter()
    forecasts=defaultdict(Counter)
    for p in sorted((OUT/"data").glob("*.json.gz")):
        room=read(p)
        held=defaultdict(dict)
        depths={}
        prior=0
        for e in room["events"]:
            kind,role=e["kind"],e.get("role")
            if kind=="cycle":
                w=e["wave"]
                depths[w]=prior
            elif kind=="adopt":
                prior+=e["decision"]["role"]!="current"
            elif kind=="delivered":
                K=("direct","natural","paid")
                Y=e["fact"]["results"]
                wins=tuple(m for j,m in enumerate(K,1) if subset_value(Y[0],Y[j])>0)
                availability["actual_"+("+".join(wins) if wins else "no_gain")]+=1
                avail="%s"%int(Y[0]==3)
                for j,m in enumerate(K,1):
                    if e["fact"]["choices"][j-1]["mode"]!="keep":
                        counts[f"practice_{m}_reference_both_{avail}"]+=1
                        counts[f"practice_{m}_gain_vs_reference_both_{avail}"]+=subset_value(Y[0],Y[j])>0
                        counts[f"practice_{m}_loss_vs_reference_both_{avail}"]+=subset_value(Y[0],Y[j])<0
            elif role in ("held_current","held_measured","held_projected"):
                held[w,e["case"]][role[5:]]=e
        for (w,root),q in held.items():
            y0=q["current"]["result"]
            for m in ("measured","projected"):
                now=q[m]
                f=hit(now,depths[w],"entry")
                if f is None:
                    continue
                a=f["route"]["chosen"]
                if a=="keep":
                    continue
                i=("direct","natural","paid").index(a)
                value=subset_value(y0,now["result"])
                c=forecasts[m+"_"+a]
                v,_,n=f["route"]["measured"][i]
                c["n"]+=1
                c["projection_sum"]+=f["route"]["projected"][i]
                c["practice_sum"]+=v
                c["real_sum"]+=value
                c["practice_unsupported"]+=n==0
    assert sum(availability.values())==audited["practice_bound"]
    assert sum(z["n"] for k,z in forecasts.items() if k.startswith("measured_"))==sum(
        audited.get("held_measured_chose_"+z,0) for z in ("act","ask","watch"))
    out=dict(opportunities=availability,observed=forecasts,practice_overlay=counts)
    with (folder/"forecast_readout.json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    main()

