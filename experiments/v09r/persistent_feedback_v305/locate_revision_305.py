"""Keep all observations fixed and measure what learned source trust changes in real actions."""
from collections import Counter
import gzip
import json

from run_305 import HERE,donor_book,read_first,read_second,restored,write
from run_303 import read_opening
from locate_use_304 import read_frame
from audit_296 import relation
from rfl_revision import Comparison,PersistentPractice


def decision(steps,book):
    u=steps[0]
    q=book.propose("joint_live",read_opening(u["opening"]))
    first=q["action"]
    next_=None
    if first==u["action"] and len(steps)>1:
        r=read_frame(steps[1]["frame"])
        next_=r.base_action
        if q["continue_"]:
            d=book.tail("live",r.first,r)
            if d.action is not None:
                next_=d.action
    return first,next_


def comp(r):
    return Comparison(r["root"],tuple(r["key"]),tuple(r["x"]),
                      r["inherited_probability"],r["recent_probability"])


def main():
    out=HERE/"receipt_analysis1"
    out.mkdir()
    assert json.loads((HERE/"audit_launch1/exit.json").read_bytes())["code"]==0
    m=json.loads((HERE/"run1/start.json").read_bytes())
    catalog=json.loads((HERE.parent/"pathway_feedback_v301/run1/start.json").read_bytes())["prior"]
    report=json.loads((HERE/"analysis1/per_life.json").read_bytes())
    c=m["contract"]
    tally=Counter()
    examples=[]
    for life in report:
        profile=life["arms"]["scoped"]
        if not any(g.get("adopt_draft",0) for g in profile.values()):
            continue
        i,seed=life["index"],life["seed"]
        old=m["prior"][i]
        _,_,archive_first,archive_second=restored(m["sources"][old["source"]],
                                                 old,c,donor_book(catalog,old["ancestor"]))
        first,second,compares=[],[],[]
        honest=blind=None
        anchors={}
        cases=set()
        setting=0
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            data=json.load(f)
        for e in data["events"]:
            k=e["kind"]
            a=e.get("arm")
            if k=="cycle":
                setting=e["wave"]
            elif k=="reached":
                first.append(read_first(e["receipt"]))
            elif k=="ordinary_observed" and a=="scoped":
                (first if e["second"] is None else second).append(
                    read_first(e["receipt"]) if e["second"] is None else read_second(e["receipt"]))
            elif k=="observed" and a=="scoped":
                if e["ideation"]["second"] is None:
                    first.append(read_first(e["fact"]))
                    if e["earlier_pair"]:
                        second.append(read_second(e["earlier_pair"]))
                else:
                    second.append(read_second(e["fact"]))
                if e["comparison"]:
                    compares.append(comp(e["comparison"]))
            elif k=="adopt" and a=="scoped":
                role=e["decision"]["role"]
                if role=="anchor":
                    honest=blind=None
                elif role=="draft":
                    f,t,history=tuple(first),tuple(second),tuple(compares)
                    reader=lambda h:PersistentPractice(archive_first,archive_second,f,t,h,
                                                        c["neighbors"],c["recent_window"],"scoped")
                    honest=reader(history)
                    blind=reader(())
            elif k=="run" and e["role"]=="held_anchor":
                anchors[e["case"]]=e["result"]
            elif k=="run" and e["role"]=="held_live" and a=="scoped" and honest is not None:
                d=e.get("decisions")
                if not d:
                    continue
                root=e["case"]
                group="hi" if data["worlds"][str(root)]["intake"]>=2 else "lo"
                area=f"{setting}/{group}"
                tally[area+"/observed_offers"]+=1
                actual=decision(d,honest)
                assert actual==(d[0]["action"],d[1]["action"] if len(d)>1 else None)
                no=decision(d,blind)
                if actual!=no:
                    tally[area+"/changed_by_learned_trust"]+=1
                    kind=relation(e["result"],anchors[root])
                    key=setting,group,kind
                    if key in cases:
                        continue
                    cases.add(key)
                    single=[]
                    for v in history:
                        less=decision(d,reader(tuple(x for x in history if x is not v)))
                        if less!=actual:
                            single.append(dict(reply=dict(root=v.root,key=v.key,x=v.x,old=v.inherited_probability,
                                                          recent=v.recent_probability),
                                               without_this_comparison=less))
                    examples.append(dict(seed=seed,wave=setting,intake=group,case=root,
                                         actual_choices=actual,without_learned_trust=no,
                                         actual_ending=e["result"],actual_anchor_ending=anchors[root],
                                         relation=kind,root_comparisons=single))
    write(out/"used_revisions.json",dict(counts=tally,examples=examples,
          scope="All held offers of actually installed scoped candidates. Only calibration weights removed, all facts remain. Reference outcomes are real; omitted-read alternatives are not executed and no result imputed."))
    print("checked:",sum(v for k,v in tally.items() if k.endswith("/observed_offers")),
          "changed:",sum(v for k,v in tally.items() if k.endswith("/changed_by_learned_trust")))


if __name__=="__main__":
    main()
