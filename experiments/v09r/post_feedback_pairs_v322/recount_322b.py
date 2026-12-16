"""Correct double-addition of one summary contrast. Do not rerun the reviewed physical cases."""
from collections import Counter,defaultdict
import json
from run_322 import C,OUT,read,move

HERE=OUT.parent


def rel(a,b):
    if b&~a:
        return "trade" if a&~b else "loss"
    return "gain" if a&~b else "same"


def one(row):
    trace=read(OUT/"data"/f"{row['seed']}.json.gz")
    v=row["counts"]
    true=Counter()
    diag=Counter()
    choices=[]
    tape=defaultdict(dict)
    for e in trace["events"]:
        if e["kind"]=="cycle":
            ward=e["wave"]
        elif e["kind"]=="adopt":
            choices.append(e["decision"]["role"])
        elif e.get("role") in ("panel_current","panel_paired","held_current","held_paired"):
            stage,m=e["role"].split("_",1)
            tape[ward,stage,e["case"]][m]=e
    for (w,stage,_),q in tape.items():
        b,a=q["current"],q["paired"]
        report=rel(a["result"],b["result"])
        true[f"{stage}_paired_vs_current_"+report]+=1
        if stage!="held":
            continue
        d=sum(x!="current" for x in choices[:w])
        h=move(a,d)
        if h is None:
            assert a["trace"]==b["trace"] and report=="same"
        else:
            t,_a,_b=h
            diag[f"act_t{t:02d}_"+report]+=1
            diag[("ordinary_reference_both" if b["result"]==3 else "ordinary_reference_missing")+"_"+report]+=1
            assert a["trace"][:t]==b["trace"][:t]
            assert a["trace"][t]["at"]["x"]==b["trace"][t]["at"]["x"]
    for pre in ("held","panel"):
        n=len(C["worlds"])*len(C["zones"])*C[pre+"_each"]
        for z in ("gain","loss","same","trade"):
            k=f"{pre}_paired_vs_current_{z}"
            assert v.get(k,0)==2*true[k],(k,v.get(k),true[k])
            v[k]=true[k]
        assert sum(v[f"{pre}_paired_vs_current_{z}"] for z in ("gain","loss","same","trade"))==n
    row["actual_when_acted"]=dict(diag)
    return row


def main():
    old=HERE/"analysis1"
    new=HERE/"analysis3"
    new.mkdir()
    records=json.loads((old/"per_life.json").read_bytes())
    total=json.loads((old/"summary.json").read_bytes())
    people=[one(v) for v in records]
    agg=Counter()
    diag=Counter()
    for a in people:
        agg.update(a["counts"])
        diag.update(a["actual_when_acted"])
    expected={k for k in agg if k.startswith(("held_paired_vs_current_","panel_paired_vs_current_"))
              and k.rsplit("_",1)[0] in ("held_paired_vs_current","panel_paired_vs_current")}
    for key in set(total["counts"])|set(agg):
        assert agg[key]*(2 if key in expected else 1)==total["counts"].get(key,0),key
    assert sum(diag["ordinary_reference_"+p+"_"+x] for p in ("both","missing")
               for x in ("gain","loss","trade","same"))==agg["held_paired_acted"]
    total["counts"]=dict(agg)
    total["actual_when_acted"]=dict(diag)
    total["correction"]="Only the two paired-versus-current stage summaries were added twice. Recounted from all reviewed raw trajectory pairs; other quantities untouched."
    for name,data in (("summary.json",total),("per_life.json",people)):
        with (new/name).open("x",encoding="utf8") as f:
            json.dump(data,f,indent=2)
    print({k:agg[k] for k in sorted(expected)},flush=True)
    print(dict(diag),flush=True)


if __name__=="__main__":
    main()

