"""Look at true immediate outcomes and true terminal outcomes on matched real trials."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json

HERE=Path(__file__).resolve().parent


def before_run_weights(z):
    all_weights={}
    for i,b in enumerate(z["history"]):
        for arm,h in b["arms"].items():
            local={}
            for row in h["generic"]["events"]+h["review"]+h["extra"]:
                if row["kind"]=="run":
                    for e in row["trace"]:
                        v=e["at"]
                        local.setdefault((row["case"],tuple(v["x"]),v["action"]),
                                         (e["made"],v["x"][1]-e["heat"]))
                if row["kind"]=="third_question":
                    local_scales=tuple(max(col)-min(col) or 1 for col in zip(*local.values()))
                    all_weights[i,arm,row["case"]]=local_scales
    return all_weights


def head(a,b):
    if a==b:
        return "same"
    if a&b==a:
        return "feedback"
    if a&b==b:
        return "random"
    return "tradeoff"


def rank(target,s,scales):
    values=tuple(max(0.,(high-got)/d) for high,got,d in zip(target,s,scales))
    return max(values),sum(values)


def report():
    report=json.loads((HERE/"analysis1/summary.json").read_bytes())
    outcomes=Counter()
    means=defaultdict(Counter)
    matrix=defaultdict(Counter)
    surprising=[]
    for item in report["seeds"]:
        if not item["entered"]:
            continue
        with gzip.open(HERE/"run1/data"/f'{item["seed"]}.json.gz',"rt",encoding="utf8") as f:
            native=json.load(f)
        scales=before_run_weights(native)
        for r in item["controlled_third_matches"]:
            outcomes["both_executed"]+=1
            x=r["random"]
            y=r["feedback"]
            if x["selected"]==y["selected"]:
                assert x["result"]==y["result"]
                outcomes["selected_same"]+=1
                continue
            outcomes["selected_different"]+=1
            key=head(x["result"],y["result"])
            outcomes[key]+=1
            target=y["prediction"]["target"]
            assert x["prediction"]["target"]==target
            w=scales[r["block"],"third_from_feedback",r["case"]]
            a,b=rank(target,x["local"],w),rank(target,y["local"],w)
            p="feedback" if b<a else ("random" if a<b else "same")
            matrix[p][key]+=1
            if p in ("feedback","random") and key in ("feedback","random") and key!=p:
                surprising.append(dict(seed=item["seed"],block=r["block"],case=r["case"],
                                       real_immediate_prefers=p,real_whole_prefers=key,
                                       actual_step=[x["local"],y["local"]],
                                       actual_end=[x["result"],y["result"]]))
            for mode,e in (("random",x),("feedback",y)):
                estimate=e["prediction"]["action_models"][str(e["selected"])]
                if estimate is not None:
                    m=means[mode]
                    m["paired_samples"]+=1
                    m["work_abs_error"]+=abs(estimate["estimate"][0]-e["local"][0])
                    m["cooling_abs_error"]+=abs(estimate["estimate"][1]-e["local"][1])
    return dict(note="Read-only matched questions with the same installed policy, retained link and preceding true C/P. Actual proxy response comparisons, not counterfactual new outcomes. Normalization fixed just before the feedback arm chose.",
                totals=outcomes,absolute_error_sums=means,actual_proxy_by_actual_whole=matrix,oppositions=surprising)


if __name__=="__main__":
    r=report()
    with (HERE/"analysis1/proxy_limits.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(r,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(r,indent=2))
