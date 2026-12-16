
"""Correct the first review's duplicated duel-vs-current key from immutable actual paths."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from review_326 import REL, relation, summarize
from run_326 import C, HERE, MODES, OUT, REPO, digest, jobs, read, write

NEW=HERE/"analysis2"


def count(job):
    i,k,*_ = job
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"])==(i,k)
    record=summarize(z)
    c=record["counts"]
    paths=defaultdict(dict)
    for q in z["events"]:
        if q["kind"]=="run" and q["role"] in ("panel_current","panel_duel","held_current","held_duel"):
            phase,mode=q["role"].split("_")
            assert mode not in paths[phase,q["case"]]
            paths[phase,q["case"]][mode]=q["result"]
    counts=Counter((phase,relation(a["duel"],a["current"])) for (phase,_),a in paths.items())
    for s in ("panel","held"):
        assert sum(counts[s,v] for v in REL)==len(C["worlds"])*len(C["zones"])*C[s+"_each"]
        for rel in REL:
            key=f"{s}_duel_vs_current_{rel}"
            n=counts[s,rel]
            # Both the per-method comparison to current and the duel-specific
            # comparison to current produced this exact same key and direction.
            assert c.get(key,0)==2*n
            c[key]=n
    return record


def main():
    NEW.mkdir()
    start,done=(json.loads((OUT/f"{s}.json").read_bytes()) for s in ("start","exit"))
    assert start["contract"]==C and done["code"]==0
    assert json.loads((HERE/"review1/exit.json").read_bytes())["code"]==1
    first=(HERE/"review1/stderr.log").read_text(encoding="utf-8")
    assert 'assert sum(c[f"{s}_{m}_vs_current_{v}"] for v in REL)==n*C[s+"_each"]' in first
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    work=jobs()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        rows=list(pool.map(count,work))
    c=Counter()
    for r in rows:
        c.update(r["counts"])
    assert c["questions"]==c["duel_trial_pairs"]==c["coverage_trial_pairs"]
    assert all(c[k]==done["totals"][k] for k in ("steps","episodes"))
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])
    for s,ms in (("panel",("current",*MODES)),("held",("current",*MODES,"installed"))):
        for m in ms:
            assert sum(c[f"{s}_{m}_vs_current_{v}"] for v in REL)==n*C[s+"_each"],(s,m)
        for m in (*MODES,"current"):
            if m!="duel":
                assert sum(c[f"{s}_duel_vs_{m}_{v}"] for v in REL)==n*C[s+"_each"],(s,m)
    delta={}
    for m in ("current","marginal","masked","coverage","first_only","direct","installed"):
        x=[r["counts"]["held_duel_both"]-r["counts"][f"held_{m}_both"] for r in rows]
        delta[m]=dict(more=sum(v>0 for v in x),less=sum(v<0 for v in x),same=sum(v==0 for v in x),net=sum(x))
    write(NEW/"summary.json",dict(counts=c,held_duel_delta_by_life=delta,inputs=len(start["inputs"]),
                                  native_rerun=False,physical_replay=False,
                                  correction="Only duplicate duel-vs-current report keys; exact physical rows counted once."))
    write(NEW/"per_life.json",rows)
    print(*(c[k] for k in ("episodes","steps","questions","held_duel_both","held_current_both")),flush=True)


if __name__=="__main__":
    main()
