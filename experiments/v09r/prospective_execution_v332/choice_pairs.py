"""Post-hoc diagnosis using only already paid paths on the same held root; no new training or environment."""
from collections import Counter
from pathlib import Path
import gzip,json,math
P=Path(__file__).resolve().parent/"run1"
arms=("hindsight_fail","live_fail","live_all","live_marginal","start")
def rel(y,z): return ("trade" if y&~z else "loss") if z&~y else ("gain" if y!=z else "same")
def d(y,z): return 1 if rel(y,z)=="gain" else -1 if rel(y,z) in ("loss","trade") else 0
summary={m:Counter() for m in arms};lives=[];examples={}
for i in range(8):
    with gzip.open(P/f"{i}.jsonl.gz","rt",encoding="utf8") as f:E=[json.loads(x) for x in f]
    by={m:Counter() for m in arms};path={};common={}
    for e in E:
        if e["event"]=="path" and e["phase"]=="held":
            path[e["root"],e["arm"],e["tag"]]=e
        if e["event"]=="common_forecast":common[e["root"]]=e
        if e["event"]=="feedback" and e["did_update"]:
            c=by[e["arm"]]
            target=("same","gain","harm").index(e["d"])
            q=e["read_conditional"][target];p=e["read_marginal"][target]
            c["paid_n"]+=1;c["knowing_actual_Z_nll_advantage"]+=math.log(max(1e-30,q)/max(1e-30,p))
    for r,f in common.items():
        z=path[r,"shared","incumbent"]["Z"];random=path[r,"shared","common_probe"]["Z"]
        for m in arms:
            row=path[r,"shared","start"] if m=="start" else path[r,m,"draft"]
            did=[j for j in row["judgments"] if j[1]!=j[2]]
            if not did:continue
            assert len(did)==1
            t,b,a,bt=did[0];c=by[m];y=row["Z"];same=(t,a)==(f["t"],f["a"])
            assert not same or random==y
            c["matched_acted"]+=1;c["same_edit"]+=same;c["diff_edit"]+=not same
            c["chosen_vs_random_"+rel(y,random)]+=1
            pc,pr=bt["value"],f["predictions"][m][0]
            for name,val,pred in (("chosen",y,pc),("random",random,pr)):
                c[name+"_vs_keep_"+rel(val,z)]+=1
                c[name+"_vs_keep_signed_sum"]+=d(val,z)
                c[name+"_forecast_vs_keep_sum"]+=pred
            if d(y,z)<0:
                c["harm_when_start_already_both"]+=z==3
                c["harm_when_start_was_not_both"]+=z!=3
                c["harm_and_random_retains_original"]+=not (z&~random)
            if not same:
                ex=dict(life=i,root=r,original=z,chosen=y,random=random,chosen_edit=[t,a],
                        random_edit=[f["t"],f["a"]],chosen_prediction=pc,random_prediction=pr)
                if not(z&~random) and z&~y: examples.setdefault(m+"_chosen_spoiled_random_kept",ex)
                if z&~random and not(z&~y): examples.setdefault(m+"_random_spoiled_chosen_kept",ex)
    for m,c in by.items():summary[m].update(c)
    lives.append(by)
with (P/"matched_choices.json").open("x",encoding="utf8") as f:
    json.dump(dict(posthoc=True,basis="hold fixed the same held roots on which this policy actually intervened; one actual random edit, not exhaustive search",
                   groups=summary,by_life=lives,examples=examples,new_rollouts=0,parameter_updates=0),f,indent=2)
for m,c in summary.items():
    n=c["matched_acted"]; print(m,n,[round(c[k+"_vs_keep_signed_sum"]/n,4) for k in ("chosen","random")],
      "chosen-v-random",[c["chosen_vs_random_"+k] for k in ("gain","loss","trade","same")],
      "spoilt successful",c["harm_when_start_already_both"],"originally failed",c["harm_when_start_was_not_both"],
      "cond NLL advantage",round(c["knowing_actual_Z_nll_advantage"]/max(1,c["paid_n"]),4))

