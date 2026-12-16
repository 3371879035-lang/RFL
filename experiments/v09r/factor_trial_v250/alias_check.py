"""Post-result diagnostic: how many first-square choices were distinguishable before any trial?"""
from collections import Counter
from itertools import combinations
import gzip, json
from pathlib import Path
import numpy as np
from readout import B, store

ROOT=Path(__file__).resolve().parent
ties=0; spread=[];draws=Counter();orig_only=0;single=0;double_top=0
for path in sorted((ROOT/"direct1").glob("*.json.gz")):
    with gzip.open(path,"rt",encoding="utf8") as z:d=json.load(z)
    f=d["focal"]
    if f is None:continue
    records=d["records"][:16]; bits=B[[r["plan"] for r in records]]
    y=np.array([r["y"] for r in records])
    n1=bits.sum(0);s1=y@bits
    n=np.stack([16-n1,n1],axis=1);s=np.stack([y.sum()-s1,s1],axis=1)
    p=(1+s[np.arange(29),B])/(2+n[np.arange(29),B]);w=np.array(d["snapshot"]["16"]["weight"]);m=p@w
    squares=[[f,f^(1<<i),f^(1<<j),f^(1<<i)^(1<<j)] for i,j in combinations(range(4),2)]
    u=np.array([p[a].max(0)@w-m[a].max() for a in squares])
    ties+=int(len(set(np.round(u,12)))==1);spread.append(float(np.ptp(u)))
    draws[str(d["direct"]["pair"])]+=1
    if d["family"]=="single":
        with gzip.open(ROOT/"run1"/path.name,"rt",encoding="utf8") as z:raw=json.load(z)
        arm=next(a for a in raw["arms"] if a["arm"]=="ordinary")
        chosen={r["plan"] for r in arm["records"][16:24]}
        single+=1;orig_only+=int(len(chosen)==1 and chosen.issubset(set(raw["schedule"]["prefix"])))
        double_top+=int(len(arm["snapshot"]["24"]["top"])==2 and min(arm["snapshot"]["24"]["top"])>=4)
report=dict(kind="descriptive post-result, raw histories only, no new interaction",incident_count=len(spread),
            first_square_six_way_ties=ties,max_first_square_spread=max(spread),tie_draws_by_pair=dict(draws),
            single_worlds=single,ordinary_only_one_familiar_combination=orig_only,ordinary_both_top_guesses_double_edit=double_top)
store(ROOT/"analysis1"/"alias_check.json",report);print(json.dumps(report))
