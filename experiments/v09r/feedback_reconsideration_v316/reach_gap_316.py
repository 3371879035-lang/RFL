"""Read-only scope diagnosis: which real late opportunities were visible to the entry reader?"""
from collections import Counter,defaultdict

from run_316 import C,Choice,HERE,OUT,marks,read,write
from rfl_feedback_reconsideration_v316 import KEEP,ACT,WAIT
from audit_296 import relation


def main():
    counts,examples=Counter(),{}
    for i in range(C["life_count"]):
        s=C["seed_start"]+i
        z=read(OUT/"data"/f"{s}.json.gz")
        for e in z["events"]:
            kind=e["kind"]
            if kind=="cycle":
                wave=e["wave"]
                triples=defaultdict(dict)
                later=defaultdict(list)
                peer={}
            elif kind=="answer":
                q=e["reached"]
                if q:
                    assert q["slot"]>=2
                    later[q["root"]].append(q)
                    counts["furthest_observed_slot"]=max(counts["furthest_observed_slot"],q["slot"]+1)
            elif kind=="drafts":
                depth=len(e["plans"]["current"]["layers"])
                entry=Choice(**e["plans"]["feedback"]["layers"][-1]["entry"])
                qread=Choice(**e["plans"]["feedback"]["layers"][-1]["late"])
                uses=qread.axis is not None and qread.axis>=11
                for root,answers in later.items():
                    base,head,early=(triples[root][k] for k in ("ordinary","scheduled_first","scheduled_next"))
                    ys=[v["result"] for v in (base,head,early)]
                    p=next((x for x in answers if all(relation(x["results"][1],y)=="gain" for y in ys)),None)
                    if p:
                        counts["actual_later_better_than_all_three"]+=1
                        t,_,a,b,_=marks(head,depth)[0]
                        frame=(*head["trace"][t]["at"]["x"],a,b)
                        m=entry.read(frame)
                        counts[f"best_later_entry_{m}"]+=1
                        if m!=WAIT:
                            examples.setdefault("entry_missed_real_later",dict(seed=s,wave=wave,case=root,
                                 first_available=t,base_first_second=ys,read=m,
                                 tested_later_slot=p["slot"]+1,tested_later_tick=p["frame"][0],
                                 tested_later_result=p["results"][1]))
            elif kind=="run":
                name=e["role"]
                root=e["case"]
                if name in ("ordinary","scheduled_first","scheduled_next"):
                    triples[root][name]=e
                elif name=="held_state":
                    peer[root]=e
                elif name=="held_feedback":
                    d=marks(e,depth)
                    if len(d)>1 and d[1][-1]==WAIT:
                        if d[-1][-1]==ACT:
                            counts["held_more_wait_then_acted"]+=1
                        elif d[-1][-1]==KEEP:
                            counts["held_more_wait_then_declined"]+=1
                        else:
                            counts["held_more_wait_ended_without_new_offer"]+=1
                    if uses and len(d)>1:
                        other=peer[root]
                        r=marks(other,depth)
                        assert len(r)>1 and d[1][:4]==r[1][:4]
                        assert e["trace"][:d[1][0]]==other["trace"][:d[1][0]]
                        if d[1][-1]!=r[1][-1]:
                            direction=relation(e["result"],other["result"])
                            counts["field_action_read_differs"]+=1
                            counts["field_switch_vs_state_"+direction]+=1
    write(HERE/"analysis1/reach_gap.json",dict(counts=counts,examples=examples,
                                              actions=dict(keep=KEEP,act=ACT,wait=WAIT)))


if __name__=="__main__":
    main()
