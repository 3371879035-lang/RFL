"""Isolate changes due to new wait answers without assigning results to unrun actions."""
from collections import Counter
from dataclasses import replace

from run_315 import C,C314,HERE,V314,Risk,experience,learn,mark,real_case,read,write
from rfl_prospective_timing_v315 import BASE,NOW,WAIT
from audit_296 import relation


def data(seed,which):
    return read(which/"run1/data"/f"{seed}.json.gz")


def main():
    total=Counter()
    examples={}
    for n in range(C["life_count"]):
        s=C["seed_start"]+n
        warm=data(C314["seed_start"]+n,V314)
        points=[p for r in warm["events"] if r.get("role")=="ordinary" for p in experience(r)]
        book={}
        depth_current=0
        raw=data(s,HERE)
        for e in raw["events"]:
            typ=e["kind"]
            if typ=="cycle":
                fresh=set()
                w=e["wave"]
                ordinary={}
                test={}
            elif typ=="answer":
                x=e["case"]
                k=x["root"]
                book[k]=replace(book[k],results=tuple(x["results"]))
                fresh.add(k)
            elif typ=="drafts":
                r=Risk(points,C["neighbors"])
                masked=[replace(q,results=(*q.results[:2],None)) if k in fresh else q
                        for k,q in book.items()]
                before,_=learn(masked,r,C,("state","risk"))
                depth=len(e["plans"]["current"]["layers"])
            elif typ=="adopt":
                if e["decision"]["role"]!="current":
                    book={}
            elif typ=="run":
                role=e["role"]
                k=e["case"]
                if role=="ordinary":
                    ordinary[k]=e
                    points.extend(experience(e))
                elif role=="scheduled_now":
                    q=real_case(ordinary[k],e,depth_current)
                    if q:
                        book[k]=q
                elif role=="held_base":
                    test[k]=e
                elif role in ("held_risk","held_state"):
                    key=role[5:]
                    d=mark(e,depth)
                    if d is None:
                        continue
                    t,a,b,live,risk=d
                    x=e["trace"][t]["at"]["x"]
                    v=(*x,a,b,risk) if key=="risk" else (*x,a,b)
                    old=before[key].read(v)
                    total[key+"_read_on_held"]+=1
                    if live!=old:
                        total[key+"_changed_by_wait_answers"]+=1
                        total[f"{key}_move_{old}_to_{live}"]+=1
                        b0=test[k]
                        rel=relation(e["result"],b0["result"])
                        total[key+"_actual_"+rel]+=1
                        if rel!="same":
                            examples.setdefault(key+"_"+rel,dict(seed=s,wave=w,case=k,tick=t,
                                without_current_wait_answers=old,used=live,actual=e["result"],base=b0["result"],
                                later=mark(e,depth,"timed")))
            # The issued decision determines the next phase's actual incumbent depth.
            if typ=="adopt":
                depth_current=depth+(e["decision"]["role"]!="current")
    write(HERE/"analysis1/wait_answers.json",dict(counts=total,examples=examples,
                                                  choices=dict(keep=BASE,now=NOW,wait=WAIT)))


if __name__=="__main__":
    main()
