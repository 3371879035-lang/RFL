"""Rehydrate the actually retained V329 hand policy from non-held development receipts."""
import sys
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
sys.path.insert(0,str(REPO/"src"))
sys.path.insert(0,str(HERE.parent/"compose_action_time_v329"))
import run_329 as v
from run_wire1 import all_jobs,path
from rfl_feedback_training_v331 import HandPolicy

def restore(job):
    i,k,*args=job
    ps,plan,tag,p,nom,facts,owns,parent,_=v.restore(i,*args)
    file=path(i,k)
    raw=v.read(file)
    assert (raw["initial"],raw["source_seed"],raw["index"])==(tag,parent["seed"],i)
    facts,owns=list(facts),list(owns)
    families,singles=[],[]
    for e in raw["events"]:
        kind,role=e["kind"],e.get("role")
        if kind=="cycle":
            assert tag==e["token"]; depth=len(plan.layers)
        elif role in ("ordinary","probe_base","self_base"):
            v.learn_natural(nom,e,v.frames(e,depth))
        elif kind in ("axis_answer","probe_fact"):
            facts.append(v.receipt(e["receipt"]))
        elif kind=="own_fact":
            f=e["receipt"]; owns.append(v.Own(v.receipt(f["fact"]),f["raw"],f["performed"]))
        elif kind=="composition_answer" and (e["source"]=="fresh" or e["token"]==raw["initial"]):
            f=e["family"]
            families.append(v.Family(*(v.receipt(f[n]) for n in ("taken","action","time","joined"))))
            singles.append(v.receipt(e["single"]))
        elif kind=="drafts":
            book=v.Book(nom,facts,owns,families,singles)
            options={"current":plan,**{m:plan.add(v.Layer(m,book)) for m in v.MODES}}
            assert all(v.normalize(s.spec())==e["plans"][m] for m,s in options.items())
        elif kind=="adopt":
            mode=e["decision"]["role"]; tag=e["chosen"]; plan=options[mode]
            if mode!="current":
                nom=defaultdict(lambda:[0,0,0,0]); facts,owns,families,singles=[],[],[],[]
    assert raw["final"]==tag
    return ps,plan,tag,p,HandPolicy(nom,facts,owns,families,singles),dict(seed=k,source=str(file.relative_to(REPO)),sha256=v.digest(file))

