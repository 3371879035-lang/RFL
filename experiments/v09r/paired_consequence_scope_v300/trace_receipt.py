"""Test a recorded reply's decision influence on later actually reached contexts."""
from dataclasses import asdict
import gzip
import json

from run_300 import HERE,compile_source,restore_fact,visit,write
from run_298 import prefix_bits
from rfl_consequence_scope import Head,Reference
from rfl_scope_learning import Context,Scope


def first(head,b,run):
    for step in run["trace"]:
        p=step["at"]
        t,w=p["t"],p["action"]
        args=tuple(p["x"]),prefix_bits(b,run,t)
        v,k=max(((head.value(Context(k,*args)),k) for k in head.keys.get((t,w),())),default=(0.,None))
        if v>0:
            return (t,w,k.try_),v
    return (),None


def main():
    path=HERE/"receipt_analysis1"
    path.mkdir()
    meta=json.loads((HERE/"run1/start.json").read_bytes())
    per=json.loads((HERE/"analysis1/per_life.json").read_bytes())
    c=meta["contract"]
    rows=[]
    for row in per:
        if not row["linked"]:
            continue
        seed=row["seed"]
        _,b,_,origin=compile_source(meta["sources"][row["source"]],c["neighbors"])
        earlier=tuple(map(restore_fact,meta["prior"][row["index"]]["earlier"]))
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            events=json.load(f)["events"]
        actual=[r for r in events if r["kind"]=="run" and r["role"] in ("ordinary_review","ordinary_reserve")]
        ref=Reference((v for r in actual for v in visit(b,r)),c["neighbors"])
        prior=earlier+tuple(restore_fact(r["fact"]) for r in events if r["kind"]=="observed_disagreement")
        received=tuple(restore_fact(r["fact"]) for r in events if r["kind"]=="received" and r["arm"]=="directed")
        full=Head(Scope(origin,prior+received,c["neighbors"]),ref,True)
        for z in row["linked"]:
            f=restore_fact(z["received"]["fact"])
            rest=tuple(q for q in received if q.root!=f.root)
            assert f in received and len(rest)==len(received)-1
            smaller=Head(Scope(origin,prior+rest,c["neighbors"]),ref,True)
            h=next(r for r in events if r.get("role")=="held_basis" and r["case"]==z["case"])
            live=next(r for r in events if r.get("role")=="held_live" and r["arm"]=="directed" and r["case"]==z["case"])
            k,v=first(full,b,h)
            assert list(k)==z["edit"] and live["result"]==z["new"]
            assert live["trace"][:k[0]]==h["trace"][:k[0]]
            other,score=first(smaller,b,h)
            p=h["trace"][k[0]]["at"]
            ctx=Context(f.context.key,tuple(p["x"]),prefix_bits(b,h,k[0]))
            rows.append(dict(seed=seed,case=z["case"],feedback=asdict(f),first_real=k,
                             first_without=other,real_value=v,without_best_value=score,
                             same_edit_value_without=smaller.value(ctx),
                             actual_baseline=h["result"],actual_live=live["result"]))
    write(path/"influence.json",dict(rows=rows,scope="Only retained gain examples from audit; response ablation keeps future other factual observations fixed and does not execute an unrealized action. Actual outcomes are both real."))
    print(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
