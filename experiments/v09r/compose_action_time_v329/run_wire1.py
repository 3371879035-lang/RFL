
"""Normalize only the wire boundary and continue untouched work after the first attempt."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import time
import traceback

import run_329 as old
from run_329 import (ACTIONS, C, HERE, REPO, ChangingArena, digest, frames,
                     normalize, propose, read, repairs, restore, write)

WIRE=json.loads((HERE/"wire1_contract.json").read_bytes())
OUT=HERE/"run2wire"


class Fresh(ChangingArena):
    def allocate(self,offset,n,zone):
        return super().allocate(offset+WIRE["fresh_root_shift"],n,zone)


def canonical_archive(row,role):
    return normalize(row) if role.startswith("archive_") else row


def execute(arena,e,r,ps,plan,p,role):
    row=old.execute(arena,e,r,ps,plan,p,role)
    row=canonical_archive(row,role)
    e[-1]=row
    return row


def untouched(phases):
    """The first native archived trace of any incomplete life may be lost.

    Identify which pair had its native first branch reached before the type
    error. Mark the whole pair unavailable; never rerun or fabricate it. No
    later pair could have been reached through the boundary in that life.
    """
    for i,w in enumerate(phases):
        for r,b in w["questions"].items():
            d=w["answers"][r]
            a,t=d.get(("active","action")),d.get(("active","time"))
            if a is None or t is None or repairs(a,b) or repairs(t,b):
                continue
            f=frames(w["ref"][r],len(w["plan"].layers))
            if propose(b,a,t,f,tuple(x.q for x in d.values()),w["m"],ACTIONS) is not None:
                q=dict(w["questions"])
                del q[r]
                return [*phases[:i],dict(w,questions=q),*phases[i+1:]],dict(stage=i,case=r,token=w["token"])
    return phases,None


def study(arena,ps,plan,tag,p,nom,tried,own,raw,phases,seed,run=execute):
    phases,lost=untouched(phases)
    row=old.study(arena,ps,plan,tag,p,nom,tried,own,raw,phases,C,seed,run=run)
    row["quarantined_archive_pair"]=lost
    return row


def all_jobs():
    keep=WIRE["retained_indices"]
    return [(i,n if i in keep else WIRE["fresh_seed_start"]+i,*a) for i,n,*a in old.jobs()]


def path(i,k):
    return (old.OUT if i in WIRE["retained_indices"] else OUT)/"data"/f"{k}.json.gz"


def life(job):
    i,k,*a=job
    ps,plan,tag,p,nom,tried,own,raw,phases=restore(i,*a)
    z=study(Fresh(k),ps,plan,tag,p,nom,tried,own,raw,phases,k)
    z.update(index=i,seed=k,source_seed=raw["seed"])
    with path(i,k).open("xb") as dst:
        with gzip.open(dst,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return z["counts"],bool(z["quarantined_archive_pair"])


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    counts,pins,code,excluded=Counter(),{},1,0
    try:
        archived_actual={s.name for s in (old.OUT/"data").iterdir()}
        work=all_jobs()
        keep=[j for j in work if j[0] in WIRE["retained_indices"]]
        todo=[j for j in work if j[0] not in WIRE["retained_indices"]]
        assert {path(i,k).name for i,k,*_ in keep}==archived_actual
        first=json.loads((old.OUT/"exit.json").read_bytes())
        assert first["code"]==1 and "shared_prefix" in (old.OUT/"failure.txt").read_text(encoding="utf8")
        last=json.loads((old.OUT/"start.json").read_bytes())
        pins={k:digest(REPO/k) for k in last["inputs"]}
        assert pins==last["inputs"]
        extra=[*(old.OUT/f for f in ("start.json","exit.json","failure.txt")),
               *(path(i,k) for i,k,*_ in keep),
               *(HERE/f for f in ("run_wire1.py","wire1_contract.json","test_wire1.py"))]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in extra)
        write(OUT/"start.json",dict(contract=C,wire=WIRE,seeds=[list(x[:2]) for x in work],inputs=pins))
        prior=Counter()
        for i,k,*_ in keep:
            prior.update(read(path(i,k))["counts"])
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for a,(result,lost) in zip(todo,pool.map(life,todo),strict=True):
                counts.update(result)
                excluded+=lost
                print(a[1],result["episodes"],result["steps"],"quarantine" if lost else "-",flush=True)
        both=counts+prior
        assert both["episodes"]<=C["max_episodes"] and both["steps"]<=C["max_steps"]
        assert both["archive_join"]==both["archive_single"]<=C["archive_candidates"]-excluded
        assert all(digest(REPO/k)==v for k,v in pins.items())
        write(OUT/"combined_captured.json",dict(totals=both,old_complete=prior,
                                                uncaptured_first_attempt_cost=None))
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,new_totals=counts,pins=len(pins),
                                  quarantined=excluded,parameter_updates=0,elapsed=time.perf_counter()-t))


if __name__=="__main__":
    main()
