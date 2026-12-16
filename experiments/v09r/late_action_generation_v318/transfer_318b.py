"""Separate real new acts from preserved acts and outcome transfer on fresh roots."""
from collections import Counter,defaultdict

from run_318 import C,HERE,OUT,marks18,read,write
from audit_296 import relation


def new_move(r,i):
    t=marks18(r,i,"changes")
    if not t:
        return None
    tick,k,prior,b=t[0]
    if k==0:
        return None
    old=marks18(r,i)[-1][3]
    return dict(tick=tick,prior=prior,old=old,act=b,new=b!=old)


def main():
    counts,examples=Counter(),{}
    for j in range(C["life_count"]):
        s=C["seed_start"]+j
        z=read(OUT/"data"/f"{s}.json.gz")
        added=0
        adopted=None
        qualified=False
        for e in z["events"]:
            k=e["kind"]
            if k=="cycle":
                w=e["wave"]
                practice=defaultdict(dict)
                panel=defaultdict(dict)
                held=defaultdict(dict)
            elif k=="drafts":
                depth=len(e["plans"]["current"]["layers"])
                assert added==depth
                for r,x in practice.items():
                    a,g,o=(x[m] for m in ("ordinary","entry_generate","entry_old"))
                    v=new_move(g,depth)
                    u=new_move(o,depth)
                    if not v:
                        continue
                    typ="new" if v["new"] else "preserved"
                    outcome=relation(g["result"],a["result"])
                    counts["practice_"+typ+"_vs_base_"+outcome]+=1
                    if v["new"] and u and v["tick"]==u["tick"]:
                        t=v["tick"]
                        assert g["trace"][:t]==o["trace"][:t]
                        assert g["trace"][t]["at"]["x"]==o["trace"][t]["at"]["x"]
                        benefit=relation(g["result"],o["result"])
                        counts["practice_actual_same_prefix_alternative_"+benefit]+=1
            elif k=="adopt":
                assert len(panel)==3*C["panel_each"] and all(len(b)==4 for b in panel.values())
                m=e["decision"]["role"]
                if m!="current":
                    added+=1
                    adopted=m
                    qualified=False
                    if m=="generate":
                        for r,v in panel.items():
                            a,g=v["current"],v["generate"]
                            if relation(g["result"],a["result"])=="gain":
                                q=new_move(g,depth)
                                if q and q["new"]:
                                    counts["accepted_panel_novel_gain"]+=1
                                    qualified=True
                                    examples.setdefault("accepted_novel_gain",dict(seed=s,wave=w,case=r,
                                        before=a["result"],after=g["result"],**q))
                        counts["accepted_with_novel_gain"]+=qualified
            elif k=="run":
                r=e["case"]
                m=e["role"]
                if m.startswith("panel_"):
                    panel[r][m[6:]]=e
                if m in ("ordinary","entry_generate","entry_old"):
                    practice[r][m]=e
                if m=="ordinary" and adopted=="generate" and qualified:
                    q=new_move(e,added-1)
                    if q and q["new"]:
                        counts["ordinary_novel_after_novel_gain_adoption"]+=1
                        examples.setdefault("later_ordinary",dict(seed=s,wave=w,case=r,after=e["result"],**q))
    write(HERE/"analysis1/transfer_verified.json",dict(counts=counts,examples=examples))


if __name__=="__main__":
    main()
