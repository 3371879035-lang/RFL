"""Remove newly observed delayed response only, preserving initial response, result, and trust."""
from collections import Counter
import gzip
import json

from run_301 import HERE,compile_source,donor_book,receipt,restore_fact,visit,write
from run_298 import prefix_bits
from rfl_consequence_scope import Reference,expected
from rfl_path_feedback import HeadWithPath
from rfl_scope_learning import Context,Scope


def applied(h,b,run,without=None):
    def value(p):
        if without is None:
            return h.value(p)
        full,_=h.laws(p)
        limited,_=without.laws(p)
        cached=h.reference.read(p)
        return sum(w*expected(cached,(limited if k.endswith("_flow") else full)[k])
                   for w,k in zip(h.weights,h.names))

    for step in run["trace"]:
        q=step["at"]
        t,w=q["t"],q["action"]
        x,lineage=tuple(q["x"]),prefix_bits(b,run,t)
        v,k=max(((value(Context(k,x,lineage)),k) for k in h.keys.get((t,w),())),default=(0.,None))
        if v>0:
            return [[t,w,k.try_]],v
    return [],None


def main():
    out=HERE/"receipt_analysis1"
    out.mkdir()
    meta=json.loads((HERE/"run1/start.json").read_bytes())
    summary=json.loads((HERE/"analysis1/per_life.json").read_bytes())
    c=meta["contract"]
    results=[]
    for row in summary:
        tests=[e for e in row["examples"] if e["a"]=="flow" and e["other"]=="initial"]
        if not tests:
            continue
        seed=row["seed"]
        old=meta["prior"][row["index"]]
        _,b,_,origin=compile_source(meta["sources"][row["source"]],c["neighbors"])
        older=tuple(map(receipt,old["path"]))
        donors=donor_book(meta["prior"],old["ancestor"])
        with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            events=json.load(f)["events"]
        r=Reference((v for q in events if q.get("role") in ("ordinary_review","ordinary_reserve")
                     for v in visit(b,q)),c["neighbors"])
        new=[receipt(e["receipt"]) for e in events if e["kind"]=="review_receipt" or
             (e["kind"]=="received" and e["arm"]=="common")]
        loglik=[e["predictive_loglik"] for e in events if e["kind"]=="received" and e["arm"]=="common"][-1]
        ll=Counter(loglik)
        paired=(*older,*new)
        scope=Scope(origin,(*map(restore_fact,old["earlier"]),*(r.fact for r in paired)),c["neighbors"])
        h=HeadWithPath(scope,r,paired,donors,"flow",ll)
        no=HeadWithPath(scope,r,older,donors,"flow",ll)
        for e in tests:
            case=e["case"]
            base=next(v for v in events if v.get("case")==case and v.get("role")=="held_basis")
            original=applied(h,b,base)
            assert original[0]==e["edit"]
            lost=applied(h,b,base,no)
            singles=[]
            families={tuple(k[1:]) for k in (*original[0],*lost[0],*e["other_edit"])}
            for f in new:
                if f.family[:2] not in families:
                    continue
                omitted=HeadWithPath(scope,r,tuple(q for q in paired if q is not f),donors,"flow",ll)
                change=applied(h,b,base,omitted)
                if change[0]!=original[0]:
                    ff=f.fact
                    singles.append(dict(receipt=ff.root,nominal=ff.nominal,actual=ff.actual,
                                        immediate=f.path.immediate,later=f.path.later,decision=change))
            results.append(dict(seed=seed,actual=e,with_real_path=original,without_current_flow=lost,
                                sensitive_to_omitting_single=singles))
    write(out/"receipt_comparison.json",dict(rows=results,scope="All audited non-identical final flow / initial draft examples, no native rerun. Only delayed-response readout removed; immediate response, actual terminal facts, and reliability remain fixed. No new outcome inferred."))
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
