
"""Review both sealed first-attempt lives and the new wire-connected study."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import run_329 as baseline
from run_329 import C, HERE, MODES, REPO, digest, normalize, read, restore, write
from run_wire1 import OUT, WIRE, all_jobs, path, study
from review_329 import REL, Replay, summarize

AN=HERE/"analysis_wire1"


class ShiftedReplay(Replay):
    def allocate(self,offset,n,zone):
        return super().allocate(offset+WIRE["fresh_root_shift"],n,zone)


def one(j):
    i,k,*args=j
    ps,plan,tag,p,nom,tried,own,raw,phases=restore(i,*args)
    z=read(path(i,k))
    assert (z["index"],z["seed"],z["source_seed"],z["initial"])==(i,k,raw["seed"],tag)
    if i in WIRE["retained_indices"]:
        a=Replay(z)
        check=baseline.study(a,ps,plan,tag,p,nom,tried,own,raw,phases,C,k,run=a.run)
        assert "quarantined_archive_pair" not in z
    else:
        a=ShiftedReplay(z)
        check=study(a,ps,plan,tag,p,nom,tried,own,raw,phases,k,run=a.run)
        q=check["quarantined_archive_pair"]
        if q is not None:
            assert str(q["case"]) not in z["archived_worlds"]
    assert normalize(check)=={key:v for key,v in z.items() if key not in ("index","seed","source_seed")}
    stats=summarize(z)
    stats["quarantined"]=z.get("quarantined_archive_pair")
    stats["original_sealed"]=i in WIRE["retained_indices"]
    return stats


def main():
    AN.mkdir()
    start,done,combined=(json.loads((OUT/f"{k}.json").read_bytes())
                         for k in ("start","exit","combined_captured"))
    assert start["contract"]==C and start["wire"]==WIRE and done["code"]==0
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        rows=list(pool.map(one,all_jobs()))
    c=Counter()
    for x in rows:
        c.update(x["counts"])
    q=sum(bool(x["quarantined"]) for x in rows)
    assert q==done["quarantined"] and c["archive_eligible"]+q==C["archive_candidates"]
    assert sum(x["original_sealed"] for x in rows)==len(WIRE["retained_indices"])
    for k in ("episodes","steps"):
        assert c[k]==combined["totals"][k]
    for s in ("archive","fresh"):
        assert c[s+"_bought"]==combined["totals"].get(s+"_join",0)==combined["totals"].get(s+"_single",0)
        assert c[s+"_eligible"]==c[s+"_bought"]+c[s+"_no_single_comparator"]
        assert sum(c[s+"_joint_vs_extra_"+r] for r in REL)==c[s+"_bought"]
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])
    for stage,roles in (("panel",("current",*MODES)),("held",("current",*MODES,"installed"))):
        for m in roles:
            assert sum(c[f"{stage}_{m}_against_current_{x}"] for x in REL)==n*C[stage+"_each"]
        for m in ("base","single","flat"):
            assert sum(c[f"{stage}_linked_compared_{m}_{x}"] for x in REL)==n*C[stage+"_each"]
    deltas={}
    for m in ("current","base","single","flat","installed"):
        d=[x["counts"]["held_linked_both"]-x["counts"][f"held_{m}_both"] for x in rows]
        deltas[m]=dict(more=sum(k>0 for k in d),less=sum(k<0 for k in d),same=sum(k==0 for k in d),net=sum(d))
    write(AN/"summary.json",dict(counts=c,held_by_life=deltas,quarantined_archive_pairs=q,
                                 initial_archive_candidates=C["archive_candidates"],
                                 input_pins=len(start["inputs"]),unrecorded_first_attempt_cost=None))
    write(AN/"per_life.json",rows)
    print(*(c[k] for k in ("episodes","steps","archive_bought","fresh_bought","held_linked_both",
                          "held_current_both")),q,flush=True)


if __name__=="__main__":
    main()
