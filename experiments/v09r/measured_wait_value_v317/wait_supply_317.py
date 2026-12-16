"""Determine whether measured waiting rejects useful tested acts or only corrects bad ones."""
from collections import Counter,defaultdict

from run_317 import C,HERE,OUT,ACT,WAIT,marks,read,write
from audit_296 import relation


def main():
    totals,examples=Counter(),{}
    for j in range(C["life_count"]):
        s=C["seed_start"]+j
        z=read(OUT/"data"/f"{s}.json.gz")
        increment=0
        for e in z["events"]:
            k=e["kind"]
            if k=="cycle":
                waiting={}
                refs={}
                panel=defaultdict(dict)
                w=e["wave"]
            elif k=="drafts":
                depth=len(e["plans"]["current"]["layers"])
            elif k=="adopt":
                m=e["decision"]["role"]
                if m=="direct":
                    for r,run in panel[m].items():
                        if relation(run["result"],panel["current"][r]["result"])=="gain":
                            q=marks(run,depth)
                            assert q
                            totals[f"retained_direct_panel_gain_entry_{q[0][-1]}"]+=1
                if m!="current":
                    increment+=1
            elif k=="run":
                r=e["case"]
                role=e["role"]
                if role=="ordinary":
                    refs[r]=e
                elif role=="entry_force":
                    waiting[r]=e
                elif role=="entry_own":
                    # This wave's depth follows from its eventual recorded current plan.
                    # Root-specific results are only classified after the stored draft receipt.
                    refs[r]=refs[r],waiting[r],e
                elif role.startswith("panel_"):
                    panel[role[6:]][r]=e
            if k=="drafts":
                for root,(b,f,p) in refs.items():
                    d=marks(p,depth)
                    if not d:
                        continue
                    q=marks(p,depth,"edits")
                    if q:
                        outcome="acted"
                    elif len(d)==1:
                        outcome="no_later_offer"
                    elif d[-1][-1]==WAIT:
                        outcome="deferred_without_offer"
                    else:
                        outcome="declined"
                    totals[outcome]+=1
                    effect=relation(p["result"],f["result"])
                    totals[outcome+"_"+effect]+=1
                    if outcome=="declined" and relation(f["result"],b["result"])=="gain":
                        totals["declined_a_force_act_that_actually_helped"]+=1
                        examples.setdefault("declined_actual_help",dict(seed=s,wave=w,case=root,
                            declined=tuple(d),forced_edits=marks(f,depth,"edits"),
                            ordinary=f"{b['result']}",force=f["result"],learned=p["result"]))
    write(HERE/"analysis1/wait_supply.json",dict(counts=totals,examples=examples))


if __name__=="__main__":
    main()
