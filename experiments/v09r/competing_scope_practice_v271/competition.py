"""Choose between executable feedback-generated scopes using real, disputed outcomes."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
V270=HERE.parent/"whole_practice_feedback_v270"
sys.path.insert(0,str(V270))
from trial_memory import WholePractice, capture_pairs, choose, code, fit
from revision import dlt, plan


def schedule(tasks,current,primary,rival,n,prefer_dispute):
    """Only program outputs on public, already reached contexts enter this choice."""
    options=[]
    for raw in tasks:
        p=raw["point"]
        if p is None:
            continue
        x=p["atoms"]
        c,a=current.at(x),primary.at(x)
        b=rival.at(x) if rival is not None else a
        if a!=b:
            options.append(dict(task=raw["id"],roles=("primary","rival"),outputs=(a,b),
                                plan_set=(c,a,b)))
        elif c!=a:
            options.append(dict(task=raw["id"],roles=("current","primary"),outputs=(c,a),
                                plan_set=(c,a,b)))
    rows=sorted(options,key=lambda x:x["roles"]!=("primary","rival")) if prefer_dispute else options
    return rows[:n],options


def select(pilot):
    # Both coordinates must be accounted for; a survival/pickup exchange isn't
    # evidence that the rival dominates. A tie is not proof that A is better.
    effect=[d for q in pilot if tuple(q["roles"])==("primary","rival")
            for d in dlt(q["runs"][0]["req"],q["runs"][1]["req"])]
    return "rival" if 1 in effect and -1 not in effect else "primary"


def capture_pilot(cycle,pilot,raw):
    result=[]
    for a in pilot:
        x,y=a["runs"];s,t=plan(x["chosen"]),plan(y["chosen"])
        assert s!=t
        result.append(dict(id=f'trial/{cycle}/{a["task"]}',task=a["task"],cycle=cycle,
                           atoms=raw[a["task"]]["point"]["atoms"],**{"from":s,"to":t},
                           before=x["req"],after=y["req"],kept=None,
                           left_actor=x["actor"],right_actor=y["actor"],
                           roles=a["roles"],source="candidate_probe"))
    return result
