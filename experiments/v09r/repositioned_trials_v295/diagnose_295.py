"""Locate where an enacted compiled edit does not share its source's causal prefix."""
from collections import Counter, defaultdict
import gzip
import json

from run_295 import HERE, fired, restore, write


def relation(n,c):
    if c&~n:
        return "trade" if n&~c else "loss"
    return "gain" if n!=c else "same"


def lineage(actor, row, t):
    return tuple((m.tick,fired(actor.anchor,m,row)) for m in actor.moves if m.tick<t)


def main():
    start=json.loads((HERE/"run1/start.json").read_bytes())
    audited=json.loads((HERE/"analysis1/summary.json").read_bytes())
    cohorts={a:defaultdict(Counter) for a in start["contract"]["arms"]}
    moved_head=defaultdict(Counter)
    detail=[]
    for entry in audited["seeds"]:
        seed=entry["seed"]
        _,actor=restore(start["sources"][entry["history"]],start["contract"]["neighbors"])
        head=actor.moves[0]
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        r={(q["arm"],q["role"],q["case"]):q for q in z["events"] if q["kind"]=="run"}
        source=defaultdict(list)
        for e in z["events"]:
            if e["kind"]!="received":
                continue
            a=e["arm"]
            b=e["evidence"]
            root=b["root"]
            t=b["tick"]
            a0=r["shared","ordinary_reuse",root]
            a1=r[a,"physical_try",root]
            if t<head.tick:
                assert fired(actor.anchor,head,a0)
                head_new=fired(actor.anchor,head,a1)
                tag="same_head" if head_new else "head_no_longer_executes"
                moved_head[a][tag]+=1
                moved_head[a][tag+"_confirmed"]+=e["supported"]
            if e["supported"]:
                key=(a,t,b["incumbent"],b["action"])
                source[key].append((root,lineage(actor,a0,t)))
        for (a,role,root),m in r.items():
            if role!="whole_proposal":
                continue
            base=r[a,"whole_revised",root]
            t=next((i for i,(v,w) in enumerate(zip(base["trace"],m["trace"]))
                    if v["at"]["action"]!=w["at"]["action"]),None)
            if t is None:
                assert base["trace"]==m["trace"]
                continue
            inc=base["trace"][t]["at"]["action"]
            act=m["trace"][t]["at"]["action"]
            q=source[a,t,inc,act]
            assert q and base["trace"][:t]==m["trace"][:t]
            actual=lineage(actor,base,t)
            effect=relation(m["result"],base["result"])
            tag="source_prefix_in_set" if any(l==actual for _,l in q) else "source_prefix_absent"
            cohorts[a][tag][effect]+=1
            if tag=="source_prefix_absent" and effect!="same":
                detail.append(dict(seed=seed,arm=a,case=root,tick=t,from_action=inc,to_action=act,live=actual,
                                   source=q,revised=base["result"],edited=m["result"]))
    for a,q in audited["arms"].items():
        for effect in ("same","loss","trade","gain"):
            assert sum(v[effect] for v in cohorts[a].values())==q.get("independent_edit_"+effect,0)
    write(HERE/"analysis1/lineage-diagnosis.json",dict(whole=cohorts,prior_head_reaction=moved_head,examples=detail))


if __name__=="__main__":
    main()
