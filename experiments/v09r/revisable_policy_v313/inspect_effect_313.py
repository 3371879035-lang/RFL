"""Distinguish an actual lag read from a fallback to the global estimate."""
from collections import Counter,defaultdict

from run_313 import C,HERE,OUT,read,write
from rfl_revisable_policy_v313 import Fact,Pattern,Question,Rule,history,learn,questions
from audit_296 import relation


def question(v):
    return Question(**dict(v,state=tuple(v["state"]),past=tuple(v["past"])))


def snapshot(v):
    return Fact(question(v["question"]),v["before"],v["after"])


def last(plan):
    return Rule(Pattern(**p) for p in plan["layers"][-1])


def receipt(row,rule,layer):
    saw_input_change = False
    for t,r in enumerate(row["route"]):
        x=row["trace"][t]["at"]["x"]
        if row["fork"] is None or t<=row["fork"] or not x[-1]:
            continue
        intent=r["intents"]
        fired=next((v for v in r["switches"] if v[0]==layer),None)
        start=fired[1] if fired else r["member"]
        past=history(row["trace"][:t])
        full=rule.route(x,past,intent,start)
        bare=rule.route(x,(),intent,start)
        axis=full.axis if full else -1
        target=full.target if full else start
        default=bare.target if bare else start
        saw_input_change |= intent[target]!=intent[default]
        if fired:
            assert (target,axis)==tuple(fired[2:])
            flag="past" if 11<=axis<11+len(past) else "fallback" if axis>=11 else "state_or_global"
            return dict(tick=t,start=start,target=target,axis=axis,read=flag,
                        value=past[axis-11] if flag=="past" else None,
                        actual_action=tuple(intent)[target],without_past_action=tuple(intent)[default],
                        changed_decision=saw_input_change)
        assert not full
    return dict(read="no_switch",changed_decision=saw_input_change)


def main():
    totals=Counter()
    examples={}
    for i in range(C["life_count"]):
        s=C["seed_start"]+i
        z=read(OUT/"data"/f"{s}.json.gz")
        book=[]
        adopted=None
        for e in z["events"]:
            typ=e["kind"]
            if typ=="cycle":
                ordinary,trial={},None
                held=defaultdict(dict)
                panels=defaultdict(list)
                w=e["wave"]
            elif typ=="question":
                q=question(e["query"])
                p=learn(book,"history").by_edge.get((q.start,q.target))
                vote=e["predictions"]
                if (vote[0]>0)!=(vote[1]>0):
                    status="lag_seen" if p and 11<=p.axis<11+len(q.past) else "no_seen_lag"
                    totals["disagreement_"+status]+=1
            elif typ in ("bound","answer"):
                book.append(snapshot(e["fact"]))
            elif typ=="drafts":
                model=e["plans"]["history"]
                layer=len(model["layers"])-1
                rule=last(model)
                paid=defaultdict(list)
                for f in book:
                    if f.after is not None:
                        q=f.question
                        paid[q.start,q.target].append(q.tick)
            elif typ=="adopt":
                winner=e["decision"]["role"]
                if winner!="current":
                    book=[]
                    adopted=(layer,rule) if winner=="history" else None
                if winner=="history":
                    rs=[r for r,b in zip(panels[winner],panels["current"],strict=True)
                        if relation(r["result"],b["result"])=="gain"]
                    for r in rs:
                        f=receipt(r,rule,layer)
                        totals["adoption_gain_"+f["read"]]+=1
                        examples.setdefault("adoption_gain",dict(seed=s,wave=w,case=r["case"],**f))
            elif typ=="run":
                r=e["role"]
                if r=="ordinary":
                    if e["result"]!=3 and not questions(e):
                        why=("no_fork" if e["fork"] is None else "no_open_later"
                             if not any(j>e["fork"] and b["at"]["x"][-1]&(3^e["result"])
                                        for j,b in enumerate(e["trace"])) else "no_different_later_intent")
                        totals["failed_without_question_"+why]+=1
                    if adopted:
                        f=receipt(e,adopted[1],adopted[0])
                        totals["adopted_history_ordinary_"+f["read"]]+=1
                        totals["adopted_history_ordinary_changed"]+=f["changed_decision"]
                        if f["changed_decision"]:
                            examples.setdefault("read_in_ordinary",dict(seed=s,wave=w,case=e["case"],**f))
                elif r.startswith("panel_"):
                    panels[r[6:]].append(e)
                elif r in ("held_history","held_state","held_base"):
                    rows=held[e["case"]]
                    rows[r[5:]]=e
                    if len(rows)==3:
                        a,b=rows["history"],rows["state"]
                        f=receipt(a,rule,layer)
                        rel=relation(a["result"],b["result"])
                        totals["held_"+f["read"]]+=1
                        totals["held_direct_choice_change"]+=f["changed_decision"]
                        if f["changed_decision"]:
                            totals["direct_vs_state_"+rel]+=1
                            if rel!="same":
                                examples.setdefault("direct_"+rel,dict(seed=s,wave=w,case=e["case"],
                                                                       history=a["result"],state=b["result"],**f))
                        if f["read"]!="no_switch":
                            ts=paid[f["start"],f["target"]]
                            assert ts
                            how="early" if f["tick"]<min(ts) else "late" if f["tick"]>max(ts) else "within"
                            totals["timing_"+how]+=1
                            totals["timing_"+how+"_"+relation(a["result"],rows["base"]["result"])]+=1
    write(HERE/"analysis1/mechanism.json",dict(counts=totals,examples=examples))


if __name__=="__main__":
    main()
