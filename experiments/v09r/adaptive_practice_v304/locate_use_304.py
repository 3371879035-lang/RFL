"""Test which acquired answers actually matter for a later executed decision, without rerunning worlds."""
import gzip
import json

from run_304 import HERE,donor_book,existed,read_opening,write
from rfl_adaptive_practice import First,Second,SparsePractice
from rfl_live_response import Response


def read_frame(raw):
    return Response(read_opening(raw["first"]),tuple(raw["current"]),raw["base_action"],tuple(raw["measured"]))


def read_first(raw):
    return First(raw["root"],read_opening(raw["where"]),raw["ordinary"],raw["ending"],
                 read_frame(raw["response"]) if raw["response"] else None)


def read_second(raw):
    return Second(raw["root"],read_frame(raw["response"]),raw["action"],raw["previous"],raw["ending"])


def next_action(e,book):
    o=read_opening(e["opening"]["opening"])
    p=book.propose("joint_live",o)
    v=e["response"]
    first=p["action"]
    later=None
    if first==e["opening"]["action"] and v:
        r=read_frame(v["frame"])
        later=r.base_action
        if p["continue_"]:
            intent=book.tail("live",r.first,r)
            if intent.action is not None:
                later=intent.action
    return first,later


def main():
    out=HERE/"receipt_analysis1"
    out.mkdir()
    assert json.loads((HERE/"audit_launch1/exit.json").read_bytes())["code"]==0
    mm=json.loads((HERE/"run1/start.json").read_bytes())
    catalog=json.loads((HERE.parent/"pathway_feedback_v301/run1/start.json").read_bytes())["prior"]
    rows=json.loads((HERE/"analysis1/per_life.json").read_bytes())
    c=mm["contract"]
    results=[]
    for row in rows:
        if not row["examples"]:
            continue
        seed=row["seed"]
        p=mm["prior"][row["index"]]
        _,_,f,t=existed(mm["sources"][row["source"]],p,c,donor_book(catalog,p["ancestor"]))
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as stream:
            z=json.load(stream)
        observed=[]
        for e in z["events"]:
            if e["kind"]=="reached":
                f.append(read_first(e["receipt"]))
            elif e["kind"]=="received" and e["arm"]=="inquiry":
                if e["proposal"]["second"] is None:
                    f.append(read_first(e["receipt"]))
                else:
                    observed.append((read_second(e["receipt"]),e))
        all_second=(*t,*(v for v,_ in observed))
        actual=SparsePractice(f,all_second,c["neighbors"])
        open_after=SparsePractice(f,t,c["neighbors"])
        for e in row["examples"]:
            y=next_action(e,actual)
            assert y==(e["opening"]["action"],e["response"]["action"] if e["response"] else None)
            without=next_action(e,open_after)
            singles=[]
            for fact,event in observed:
                reduced=SparsePractice(f,tuple(x for x in all_second if x is not fact),c["neighbors"])
                z=next_action(e,reduced)
                if z!=y:
                    singles.append(dict(slot=event["slot"],held_read_with_one_less=z,reply=event["receipt"]))
            results.append(dict(seed=seed,case=e["case"],against=e["compare"],outcome=e["outcome"],
                actual_return=e["result"],comparator_return=e["other"],incumbent_return=e["incumbent"],
                real=y,without_purchased_tail_replies=without,changed_by_single_reply=singles))
    write(out/"use.json",dict(rows=results,
        scope="Every retained inquiry example persisted by the full recorder. Readout removes actual tail receipts only; keeps observed firsts, past data, triggers and real response. A different first does not manufacture an alternative future response; null means not read. No new terminal outcome or deployment." ))
    print("examined:",len(results),"changed:",sum(bool(x["changed_by_single_reply"]) for x in results))


if __name__=="__main__":
    main()
