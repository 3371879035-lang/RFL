"""Test a concrete representation omission with already executed ordinary-first alternatives."""
from collections import Counter,defaultdict
import json
import numpy as np

from run_321 import OUT,read,hit
from rfl_recurrence import subset_value
from audit_296 import relation

K=32


def main():
    q=OUT.parent/"analysis1"
    tally=json.loads((q/"summary.json").read_bytes())["counts"]
    examples={}
    blocks=defaultdict(list)
    transitions=Counter()
    for p in sorted((OUT/"data").glob("*.json.gz")):
        z=read(p)
        actual={}
        roll=defaultdict(dict)
        depth=0
        ds={}
        for e in z["events"]:
            k,role=e["kind"],e.get("role")
            if k=="cycle":
                w=e["wave"]
                ds[w]=depth
            elif role=="dev_current":
                actual[e["case"]]=e
            elif k=="receipt" and e["mode"]=="watch" and e["fact"]["after"] is not None:
                f=e["fact"]
                t=f["frame"][0]
                ref=actual[f["root"]]
                step=ref["trace"][t+1]["at"]
                pre=(*f["frame"],*f["reply"])
                post=(*step["x"][3:8],step["action"])
                truth=[subset_value(f["reference"],y) for y in f["after"]]
                blocks[w,f["probe"]].append((z["seed"],f["root"],pre,post,truth))
            elif k=="adopt":
                depth+=e["decision"]["role"]!="current"
            elif role in ("held_measured","held_projected"):
                roll[w,e["case"]][role[5:]]=e
        for (w,_),r in roll.items():
            a,b=(hit(r[m],ds[w],"entry") for m in ("measured","projected"))
            if not a or a["offer"]["mode"]==b["offer"]["mode"]:
                continue
            g=relation(r["measured"]["result"],r["projected"]["result"])
            transitions[("to_keep" if a["offer"]["mode"]=="keep" else "to_another_action")+"_"+g]+=1
    assert sum(map(len,blocks.values()))==tally["development_watch_opened"]
    assert sum(transitions.values())==sum(tally.get("held_route_change_"+x,0) for x in ("gain","loss","trade","same"))
    scores={m:Counter() for m in ("before+reply","plus_actual_next")}
    duplicates=Counter()
    for (w,operation),batch in blocks.items():
        collision={}
        for seed,r,x,n,y in batch:
            if x in collision:
                p0,r0,n0,y0=collision[x]
                duplicates["same_input"]+=1
                if n!=n0:
                    duplicates["different_visible_next"]+=1
                    if any(a>0>b or b>0>a for a,b in zip(y,y0,strict=True)):
                        duplicates["opposite_actual_action_effect"]+=1
                    examples.setdefault("same_input_different_next",dict(wave=w,operation=operation,input=x,
                          rows=[dict(seed=p0,root=r0,next=n0,effect=y0),dict(seed=seed,root=r,next=n,effect=y)]))
            else:
                collision[x]=(seed,r,n,y)
        for life in {r[0] for r in batch}:
            train=[r for r in batch if r[0]!=life]
            test=[r for r in batch if r[0]==life]
            if len(train)<K:
                continue
            ax,an,ay=(np.array([r[i] for r in train]) for i in (2,3,4))
            wx=np.maximum(np.ptp(ax,axis=0),1)
            wn=np.maximum(np.ptp(an,axis=0),1)
            for _,r,x,n,y in test:
                u=(np.abs(ax-x)/wx).mean(axis=1)
                v=(np.abs(an-n)/wn).mean(axis=1)
                for m,d in (("before+reply",u),("plus_actual_next",(u+v)/2)):
                    j=np.argsort(d,kind="stable")[:K]
                    wts=(1+d[j])**-2
                    # Predict loss/same/gain for each of the four actually run second actions.
                    P=np.stack([((ay[j]==c)*wts[:,None]).sum(axis=0) for c in (-1,0,1)],axis=1)
                    P=(P+[.5,2.,.5])/(3+wts.sum())
                    actual=np.eye(3)[np.array(y)+1]
                    ws=scores[m]
                    ws["brier_sum"]+=float(((P-actual)**2).sum(axis=1).mean())
                    mean=P[:,2]-P[:,0]
                    k=int(np.argmax(mean))
                    ws["n"]+=1
                    ws["readouts"]+=bool(mean[k]>0)
                    ws["actual_selected_signed"]+=int(y[k]) if mean[k]>0 else 0
                    ws["had_gain"]+=any(t>0 for t in y)
    p=q/"next_context_readout.json"
    out=dict(neighbors=K,branches=sum(map(len,blocks.values())),paired_mode_transitions=transitions,
             collisions=duplicates,examples=examples,diagnostic=scores)
    with p.open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    main()

