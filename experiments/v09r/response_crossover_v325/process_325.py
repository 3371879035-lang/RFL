"""Read the observed mechanism of the actual four branches, without resimulating them."""
from collections import Counter
import json
from run_325 import HERE,OUT,read
from rfl_recurrence import subset_value


def delta(a,b,t):
    x=a["trace"][t]; y=b["trace"][t]
    # All differences here are from actual paired traces, not inputs available to the online actor.
    w=sum(x["remaining"])-sum(y["remaining"])
    return (w,y["heat"]-x["heat"])


def endings(ys):
    a,b,c,d=ys
    v=tuple(int(bool(b&m))-int(bool(a&m)) for m in (1,2))
    z=tuple(int(bool(d&m))-int(bool(c&m)) for m in (1,2))
    return v,z


def main():
    c=Counter()
    ex={}
    for file in sorted((OUT/"data").glob("*.json.gz")):
        z=read(file)
        cached={}
        for e in z["events"]:
            key=e["kind"]
            if key=="cycle":
                w=e["wave"]
                cached={}
            elif key=="run" and e["role"] in ("diagnose_current","first_trial","hold_original","hold_altered"):
                cached[e["case"],e["role"]]=e
            elif key=="first_fact" and e["crossed"] is not None:
                s=e["fact"]["site"]; t=s["tick"]; i=s["root"]
                rs=[cached[i,k] for k in ("diagnose_current","first_trial","hold_original","hold_altered")]
                a,b,u,v=rs
                assert a["trace"][:t+1]==u["trace"][:t+1] and b["trace"][:t+1]==v["trace"][:t+1]
                ys=[p["result"] for p in rs]
                assert ys==e["crossed"]["results"]
                before=delta(a,b,t)
                again=delta(a,b,t+1)
                fixed=delta(u,v,t+1)
                aa,bb=endings(ys)
                c["reviewed"]+=1
                c["vector_changed"]+=aa!=bb
                c["deadline_effect_changed"]+=aa[0]!=bb[0]
                c["integrity_effect_changed"]+=aa[1]!=bb[1]
                c["second_step_contrast_changed"]+=again!=fixed
                qs=subset_value(ys[0],ys[1]),subset_value(ys[2],ys[3])
                if qs[0]*qs[1]<0:
                    c["opposite"]+=1
                    name="opposite_second_step_changed" if again!=fixed else "opposite_second_step_same"
                    c[name]+=1
                    ex.setdefault(name,dict(seed=z["seed"],wave=w,case=i,first_t=t,outcomes=ys,
                                              actions=[[r["trace"][j]["at"]["action"] for j in (t,t+1)] for r in rs],
                                              first_measured_work_heat=before,usual_after_next=again,
                                              held_after_next=fixed,outcome_goal_differences=(aa,bb)))
    with (HERE/"process_readout.json").open("x",encoding="utf8") as f:
        json.dump(dict(counts=c,examples=ex),f,indent=2)
    print(json.dumps(c,indent=2),flush=True)


if __name__=="__main__":
    main()

