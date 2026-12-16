"""Test whether adaptive inquiry is valuing a change of mind or spending on blank priors."""
from collections import Counter
import gzip
import json

from run_297 import HERE,write
from audit_297 import relation


def key(q):
    return tuple(q[n] for n in ("t","was","try_"))


def run():
    proof=json.loads((HERE/"analysis1/summary.json").read_bytes())
    start=json.loads((HERE/"run1/start.json").read_bytes())
    counters={a:Counter() for a in start["contract"]["arms"]}
    negative_examples=[]
    chains=[]
    for life in proof["seeds"]:
        seed=life["seed"]
        source=start["sources"][life["source"]]
        known={tuple(x["evidence"][n] for n in ("tick","incumbent","action"))
               for x in source["origin"] if x["positive"]}
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            raw=json.load(f)
        q={}
        histories={a:{} for a in counters}
        revisit={a:set() for a in counters}
        prior_by_id={a:{} for a in counters}
        studied={a:0 for a in counters}
        for e in raw["events"]:
            kind,x,a=e["kind"],e.get("case"),e.get("arm")
            if kind=="inquiry":
                q[a,x]=e
                k=key(e["context"]["key"])
                if e["family"]=="validate":
                    studied[a]+=1
                    if k in histories[a]:
                        revisit[a].add(k)
            elif kind=="actual":
                here=q[a,x]
                book=here["read"]
                count=counters[a]
                row=e["evidence"]
                goal=relation(row["actual"],row["nominal"])
                k=key(row["context"]["key"])
                if e["family"]=="seek" and e["sign"]==1:
                    assert k not in histories[a] and k not in known
                    histories[a][k]=e
                if (e["family"]=="seek" and not (book["from_roots"] or book["to_roots"])
                    and book["backup_mean"]==0 and row["nominal"]==0):
                    assert abs(book["impact"]-.25)<1e-12
                    count["seek_blank_prior_quarter"]+=1
                    count["seek_blank_prior_quarter_"+goal]+=1
                    count["seek_blank_prior_when_both_available"]+=all(book["roots_by_family"].values())
                removed=here["without_recent"]
                if removed and removed["sign"]==-1 and removed["family"]=="validate" and e["family"]=="seek":
                    earlier=prior_by_id[a][removed["removed"]]
                    count["after_loss_move_to_seek_"+goal]+=1
                    negative_examples.append(dict(seed=seed,removed=earlier,without=removed,actual=e))
                prior_by_id[a][x]=e
        for a,z in counters.items():
            z["no_validation_lives"]+=studied[a]==0
            z["validate_at_most_four_lives"]+=studied[a]<=4
            z["discovered_motifs"]+=len(histories[a])
            z["discovered_then_revisited"]+=len(revisit[a])
        for e in life["actual_adoptions"]:
            a=e["arm"]
            enact={tuple(q) for r in e["actual_edits"] for q in r}
            still=raw["final"][a]["kind"]=="scoped" and bool(raw["final"][a]["destination"])
            if enact & revisit[a]:
                chains.append(dict(seed=seed,arm=a,keys=sorted(enact&revisit[a]),kept_on_recheck=still))
    assert sum(v for k,v in counters["adaptive"].items() if k.startswith("after_loss_move_to_seek_"))==(
        proof["arms"]["adaptive"]["negative_switches_to_seek"])
    write(HERE/"analysis1/allocation_diagnosis.json",dict(total=counters,negative_switches=negative_examples,
                                                       newly_discovered_rechecked_and_adopted=chains))


if __name__=="__main__":
    run()
