"""Read what the actor knew about ruining a healthy task before its already archived choice."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from run_322 import C,HERE,OUT,Fact,Memory,Site,Visit,jobs,move,read,recover,sites


def typed(x):
    return Site(x["root"],x["tick"],tuple(x["past"]),tuple(x["current"]),x["action"])


def summary_one(job):
    i,s,*args=job
    _,_,_,_,nom,facts,_=recover(i,*args)
    z=read(OUT/"data"/f"{s}.json.gz")
    mem=Memory(nom,facts)
    totals=Counter()
    depth=0
    cases={}
    for e in z["events"]:
        k,role=e["kind"],e.get("role")
        if k=="cycle":
            d=depth
            cases={}
        elif role in ("ordinary","diagnose_current","practice_current"):
            for q in sites(e,d):
                mem.learn(Visit(q,e["result"]))
        elif k=="receipt" and e["arm"] in ("active","shared"):
            f=e["fact"]
            mem.hear(Fact(typed(f["site"]),f["trial"],f["base"],f["result"],tuple(f["bill"])))
        elif k=="drafts":
            frozen=mem.view
        elif k=="adopt" and e["decision"]["role"]!="current":
            mem=Memory()
            depth+=1
        elif role=="held_current":
            cases[e["case"]]=e
        elif role=="held_paired" and (m:=move(e,d)) is not None:
            t,a,b=m
            q=next(s for s in sites(e,d) if s.tick==t)
            assert q.action==a and frozen.choose(q,"paired")[0]==b
            reference=cases[e["case"]]
            p=frozen.read(q,b).nominal[3]
            y,w=frozen.by_pair[a,b].rows(q,False,None)
            n=sum(int(v)//4==3 for v in y)
            yy=np.asarray(y,dtype=int)
            ww=np.asarray(w,dtype=float)
            z3=yy//4==3
            hazard=float(ww[z3 & (yy%4!=3)].sum()/(2+ww[z3].sum()))
            k=("none" if n==0 else "one_to_two" if n<=2 else "three_plus")
            g=totals
            g["acted"]+=1
            g["expected_healthy"]+=p
            healthy=reference["result"]==3
            g["observed_healthy"]+=healthy
            if healthy:
                g["healthy_"+k]+=1
                g["healthy_"+k+"_expected_loss"]+=hazard
                g["healthy_"+k+"_actual_loss"]+=e["result"]!=3
                g["healthy_expected_loss"]+=hazard
                g["healthy_actual_loss"]+=e["result"]!=3
                g["healthy_expected_healthy"]+=p
    return totals


def main():
    q=HERE/"analysis3"
    old=json.loads((q/"summary.json").read_bytes())
    tot=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for a in pool.map(summary_one,jobs()):
            tot.update(a)
    d=old["actual_when_acted"]
    assert tot["acted"]==old["counts"]["held_paired_acted"]
    assert tot["healthy_actual_loss"]==d["ordinary_reference_both_loss"]
    assert tot["observed_healthy"]==d["ordinary_reference_both_loss"]+d["ordinary_reference_both_same"]
    with (q/"healthy_support_readout.json").open("x",encoding="utf8") as f:
        json.dump(tot,f,indent=2)
    print(json.dumps(tot,indent=2),flush=True)


if __name__=="__main__":
    main()

