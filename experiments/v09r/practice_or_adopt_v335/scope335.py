"""Exact retrospective ceiling for the fixed intervention interface on the recorded task set."""
from pathlib import Path
from collections import Counter,defaultdict
from audit335 import R,loadlines,rd
import json
def main():
    groups=defaultdict(Counter);per=[];n=Counter()
    for i in range(8):
        rows=defaultdict(dict);clock={};offered={};picks={}
        for q in loadlines(R/f"{i}.jsonl.gz"):
            if q["event"]=="origin":clock=q["modes"]
            if q.get("phase")!="held" or q.get("tag")!="policy":continue
            m,r=q["arm"],q["root"]
            if q["event"]=="path" and m in ("base","incumbent","hold","wait","coupled"):
                rows[r][m]=q["Z"]
            if q["event"]=="choice" and m=="wait":
                offered[r]=q["offer"] is not None;picks[r]=q["pick"]
        local=Counter()
        for r,q in rows.items():
            yes=offered[r];mode=clock[str(r)];K,W,E=(q[m] for m in ("hold","wait","coupled"));b=q["base"];inc=q["incumbent"]
            possible=3 in (K,W,E)
            if not yes:assert K==W==E and (picks[r] is not None or b==W)
            else:assert K==b
            v=dict(n=1,original_both=int(b==3),retained_both=int(inc==3),forced_clock_both=int(W==3),
                   K_on_offer_both=int(K==3),E_on_offer_both=int(E==3),any_permitted_both=int(possible),
                   picked_old=int(picks[r] is not None),clock_loses_both_vs_original=int(b==3 and W!=3),
                   clock_gains_both_vs_original=int(b!=3 and W==3),three_answers_equal=int(K==W==E))
            typ="offer" if yes else "no_offer"
            for g in (typ,typ+"/"+mode):groups[g].update(v)
            n.update(v);local.update(v)
        per.append(dict(source=i,**local))
    assert n["n"]==1536 and n["original_both"]==rd(R/"audited.json")["summary"]["held"]["base"]["both"]
    result=dict(definition="Per-root attainable joint success, not a runnable policy: choose among actual three full paths at a nomination; old clock mandatory otherwise.",all=n,by_observed_nomination_and_clock=groups,per_source=per)
    with (R/"scope_ceiling.json").open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2)
    for k,v in groups.items(): print(k, v["n"],v["picked_old"],v["original_both"],v["forced_clock_both"],v["clock_gains_both_vs_original"],v["clock_loses_both_vs_original"],v["any_permitted_both"])
if __name__=="__main__":main()
