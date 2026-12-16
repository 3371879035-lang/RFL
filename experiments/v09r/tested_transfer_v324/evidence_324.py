"""Find actual transfer witnesses, not just variations in suggestions."""
from collections import Counter
import json
from run_324 import OUT,HERE,read


def direction(r,b):
    return -1 if r&~b else int(r!=b)


def main():
    c=Counter()
    ex={}
    for path in sorted((OUT/"data").glob("*.json.gz")):
        data=read(path)
        for e in data["events"]:
            v=e["kind"]
            if v=="cycle":
                wave=e["wave"]
            if v=="committed":
                orders={(m,q["want"]["site"]["root"]):q for m,z in e["lists"].items() for q in z}
                a={m:set(q["want"]["site"]["root"] for q in z) for m,z in e["lists"].items()}
                c["distinct_transfer_local_phase"]+=a["transfer"]!=a["local"]
                c["distinct_transfer_coverage_phase"]+=a["transfer"]!=a["coverage"]
                c["nonzero_future_phase"]+=any(q["future"]>1e-12 for q in e["lists"]["transfer"])
                c["nonzero_local_phase"]+=any(q["local"]>1e-12 for q in e["lists"]["local"])
            if v=="answer":
                a=e["arm"]
                f=e["fact"]
                t=f["site"]["root"]
                q=orders[a,t]
                d=q["donor"]
                if d is None:
                    continue
                assert f["trial"]==d["trial"] and f["site"]["current"][-1]==d["site"]["current"][-1]
                assert f["site"]["action"]==d["site"]["action"] and f["site"]["root"]!=d["site"]["root"]
                c[a+"_supported_by_real_donor"]+=1
                if f["base"]!=d["base"]:
                    continue
                p=direction(d["base"],d["result"])
                r=direction(f["base"],f["result"])
                signif="opposite" if p*r<0 else "same" if p==r else "different"
                c[a+"_same_original_"+signif]+=1
                if signif=="opposite":
                    ex.setdefault(a+"_opposite_real_feedback",
                                  dict(seed=data["seed"],wave=wave,source=d,destination=f,scope=q["scope"],
                                       recipient_decisions_changed=e["other"],log_ratio=e["loglr"],
                                       future_estimate=q["future"]))
    with (HERE/"donor_readout.json").open("x",encoding="utf8") as f:
        json.dump(dict(counts=c,examples=ex),f,indent=2)
    print(json.dumps(c,indent=2),flush=True)


if __name__=="__main__":
    main()

