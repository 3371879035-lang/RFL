"""Count distinct real root episodes and isolate feedback that altered a draft."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json

from run import C,A,T,read,restore,origins,canon
from reach import receive,plan


HERE=Path(__file__).resolve().parent


def observe(agent,saved):
    row=saved["fact"]
    fact,new=receive(agent,row["id"],row["cycle"],dict(point=dict(atoms=row["atoms"])),
                     [q["req"] for q in saved["played"]])
    assert canon(fact)==row and canon(new)==saved["opened"]


def review():
    p=HERE/"run1";meta=json.loads((p/"start.json").read_bytes())
    ancestry=[read(Path(q[0])) for q in meta["cohort"]]
    source={(r["seed"],r["cycle"]):r for r in origins()}
    out={m:Counter() for m in A};cases=[]
    for f in sorted((p/"data").glob("*.gz")):
        z=read(f);src=ancestry[z["case_index"]];v=src["origin"]
        agents={m:restore(source[v["seed"],v["cycle"]],z["source_round"],src)[0] for m in A}
        for c in z["life"]:
            for m in A:
                info=c["practice"][m];s=info["search"]
                origin=list(range(s["roots"]))
                for r in s["edges"]:
                    assert len(origin)==r["child"]
                    origin.append(origin[r["parent"]])
                new=[x for x in s["hit"] if x>=s["roots"]]
                distinct={origin[j] for j in new};a=agents[m]
                targets=[x["id"] for x in info["feedback"] if x["target"] and x["id"].startswith("edge/")]
                idx={n["raw"]["id"]:n["index"] for n in s["nodes"]}
                used={origin[idx[j]] for j in targets}
                t=out[m]
                t.update(new_goal_roots=len(distinct),target_receipts_new_roots=len(used),
                         stages_concentrated_multiple=int(len(new)>1 and len(distinct)==1),
                         distinct_new_observations=len({tuple(s["nodes"][j]["reading"]) for j in new}))
                consider=bool(targets and c["kept"][m] and c["draft"][m]["kind"]=="local evidence")
                src_only=deepcopy(a) if consider else None
                for trial in info["feedback"]:
                    observe(a,trial)
                    if src_only is not None and trial["id"] not in targets:
                        row=trial["fact"]
                        receive(src_only,row["id"],row["cycle"],dict(point=dict(atoms=row["atoms"])),
                                [q["req"] for q in trial["played"]])
                h,kind=a.draft(c["epoch"])
                assert canon(h)==c["draft"][m]["rule"] and kind==c["draft"][m]["kind"]
                if src_only is not None:
                    b,bk=src_only.draft(c["epoch"]);real=a.policy(h);counter=src_only.policy(b)
                    t.update(kept_local_with_reached_receipt=1,
                             reached_receipt_changed_draft=int(real.id!=counter.id))
                    if real.id!=counter.id:
                        vld=c["validation"]
                        confirmed=[dict(task=q["task"],current=q["results"][m+"/current"]["req"],
                                        rewritten=q["results"][m+"/candidate"]["req"])
                           for q in vld["actual"]
                           if q["results"][m+"/current"]["req"]!=q["results"][m+"/candidate"]["req"]]
                        cases.append(dict(seed=z["seed"],cycle=c["cycle"],method=m,case_index=z["case_index"],
                                          omitted_exact=targets,actual=canon(h),draft_if_conditions_omitted=canon(b),
                                          changed_requirements_on_independent_confirmation=confirmed))
                original={q["task"]:q["results"] for q in c["validation"]["actual"]}
                for proof in c["validation"]["feedback"][m]:
                    row=proof["fact"];p=original[row["id"].split("/",2)[2]]
                    x,y=p[m+"/current"],p[m+"/candidate"]
                    raw=plan(x["chosen"]),plan(y["chosen"])
                    assert raw in (a.pair,a.pair[::-1])
                    D,O=(x,y) if raw==a.pair else (y,x)
                    fact,new=receive(a,row["id"],row["cycle"],dict(point=dict(atoms=row["atoms"])),[D["req"],O["req"]])
                    assert canon(fact)==row and canon(new)==proof["opened"]
    return dict(native_calls=0,roles=out,cases=cases,
                limitation="Omit actual answers from new target edges while holding all other actual selected receipts fixed. This only isolates immediate hypothesis inference, not a rerun or a claim about the omitted alternative's future outcomes. Distinct roots are physical source episodes, not an independent statistical N for all branch nodes.")


if __name__=="__main__":
    d=review()
    with (HERE/"analysis1/reach_readback.json").open("x",encoding="utf8") as f:
        json.dump(d,f,indent=2,allow_nan=False)
    print(json.dumps(d,indent=2))
