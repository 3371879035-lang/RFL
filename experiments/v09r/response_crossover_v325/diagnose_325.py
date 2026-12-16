"""Locate the gap between changed feedback estimates and a changed real action."""
from collections import Counter
import json

from run_325 import HERE,OUT,Next,Follow,Tail,bits,decision,read


def sample(f):
    n=f["next"]
    o=Next(bits(n["site"]),n["first"],tuple(n["feedback"]),tuple(n["current"]),n["normal"])
    return Follow(o,f["second"],f["base"],f["altered"],tuple(f["steps"]))


def main():
    summary=json.loads((HERE/"analysis1/summary.json").read_bytes())["counts"]
    c=Counter()
    for p in sorted((OUT/"data").glob("*.json.gz")):
        z=read(p)
        layers=0
        copied=[]
        for e in z["events"]:
            k,role=e["kind"],e.get("role")
            if k=="cycle":
                depth=layers
                ready=None
                frozen_source=None
            elif k=="tail_fact":
                copied.append(sample(e["record"]))
            elif k=="adopt":
                if e["decision"]["role"]!="current":
                    layers+=1
                    frozen_source=tuple(copied)
            elif role in ("practice_2","practice_3","held_live"):
                tail=decision(e,depth,"tail")
                if tail is None or not tail["opened"]:
                    continue
                if ready is None:
                    ready=Tail(copied if frozen_source is None else frozen_source)
                s=decision(e,depth,"entry")
                u=Next(bits(s["site"]),tail["first"],tuple(tail["feedback"]),tuple(tail["current"]),tail["prior"])
                expect={}
                underlying={}
                for mode in ("blind","immediate","live"):
                    a,lookup=ready.read(u,mode)
                    expect[mode]=u.normal if a is None else a
                    underlying[mode]=tuple(round(k[0],12) for k in lookup)
                assert expect["live"]==tail["action"]
                label="held" if role=="held_live" else "practice"
                c[label+"_open"]+=1
                c[label+"_changed"]+=expect["live"]!=u.normal
                for m in ("blind","immediate"):
                    c[label+"_scored_differently_"+m]+=underlying[m]!=underlying["live"]
                    c[label+"_proposal_changes_"+m]+=expect[m]!=expect["live"]
                if expect["live"]!=u.normal:
                    same_edge=sum((r.next.first,r.second,r.next.normal,r.next.current[-1])==
                                  (u.first,expect["live"],u.normal,u.current[-1])
                                  for r in ready.rows)
                    c[label+"_used_no_exact_second_edge_and_goal_support"]+=same_edge==0
                    c[label+"_used_at_least_two_exact_second_edge_and_goal_support"]+=same_edge>=2
            if k=="adopt" and e["decision"]["role"]!="current":
                # Keep this stage's frozen reading for held evaluation; clear before the following stage.
                copied=[]
    assert c["held_changed"]==summary["held_live_really_changed_tail"]
    assert c["held_proposal_changes_blind"]==0 and c["held_proposal_changes_immediate"]==0
    with (HERE/"choice_readout.json").open("x",encoding="utf8") as f:
        json.dump(c,f,indent=2)
    print(json.dumps(c,indent=2),flush=True)


if __name__=="__main__":
    main()

