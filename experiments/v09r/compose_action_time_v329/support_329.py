
"""Check whether the learned linking law actually had contrasting support."""
from collections import Counter, defaultdict
import json

from run_329 import HERE, read, receipt, write
from run_wire1 import OUT, all_jobs, path


def main():
    assert json.loads((OUT/"exit.json").read_bytes())["code"]==0
    counts=Counter()
    support_examples={}
    for i,s,*_ in all_jobs():
        row=read(path(i,s))
        token=row["initial"]
        facts=[]
        for x in row["events"]:
            k=x["kind"]
            if k=="composition_answer" and x["token"]==token:
                r=x["family"]
                old,target=receipt(r["taken"]),receipt(r["joined"])
                facts.append((target,old.q.frame.now.tick < target.q.frame.now.tick))
            elif k=="cycle":
                assert x["token"]==token
                w=x["wave"]
            elif k=="drafts":
                counts["decisions_to_keep_total"]+=1
                assert len(facts)==x["plans"]["linked"]["layers"][-1]["counts"][2]
                groups=defaultdict(list)
                for r,q in facts:
                    groups[r.q.key].append((r,q))
                repeats=[(k,group) for k,group in groups.items() if len(group)>1]
                link=[(k,group) for k,group in repeats if sum(use for _,use in group)>1]
                mixed=[(g,rs) for g,rs in link if len({r.direction for r,use in rs if use})>1]
                opposite=[(g,rs) for g,rs in link if {1,-1}<={r.direction for r,use in rs if use}]
                counts["with_any_paid_composition"]+=bool(facts)
                counts["with_repeated_key"]+=bool(repeats)
                counts["with_two_usable_temporal_anchors"]+=bool(link)
                counts["with_different_observed_directions_in_key"]+=bool(mixed)
                counts["with_opposite_observed_directions_in_key"]+=bool(opposite)
                native=False
                for _,rs in opposite:
                    by=defaultdict(set)
                    for r,ok in rs:
                        if ok:
                            by[r.native].add(r.direction)
                    native|=any({1,-1}<=v for v in by.values())
                counts["with_opposed_and_same_original_terminal"]+=native
                if opposite:
                    support_examples.setdefault("paired_opposition",dict(seed=s,wave=w,
                        examples=[dict(key=g,roots=[r.q.frame.now.root for r,u in rs],
                                       outcomes=[(r.native,r.changed) for r,u in rs]) for g,rs in opposite]))
            elif k=="adopt":
                if x["chosen"]!=token:
                    facts=[]
                token=x["chosen"]
    assert counts["decisions_to_keep_total"]==216
    loc=HERE/"support_readout.json"
    assert not loc.exists()
    write(loc,dict(counts=counts,examples=support_examples,physical_rollouts=0))
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
