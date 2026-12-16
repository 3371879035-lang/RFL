"""Same-state, actually executed whole continuations become next-round scope evidence."""
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V269 = HERE.parent/"decision_coupled_trial_v269"
sys.path.insert(0,str(V269))
from questions import View, code, disagreement, key
from applicability import infer_weighted, packet, suggest
from revision import category, dlt, plan


class WholePractice:
    def __init__(self):
        self.by = defaultdict(list)
        self.ids = set()

    def earlier(self, q, cycle):
        return [r for r in self.by.get(q,()) if r["cycle"] < cycle]

    def record(self, cycle, pairs):
        for x in pairs:
            a,b=plan(x["from"]),plan(x["to"])
            assert a!=b and x["cycle"]==cycle and x["id"] not in self.ids
            self.ids.add(x["id"])
            for u,v,f,g in ((a,b,x["before"],x["after"]),(b,a,x["after"],x["before"])):
                d=dlt(f,g)
                self.by[u,v].append(dict(id=x["id"],cycle=cycle,atoms=x["atoms"],
                    **{"from":u,"to":v},source="whole_actual",reverse=(u!=a),kept=x["kept"],
                    anchor_reply=f,alternative_reply=g,delta=d,y=category(d)))


def capture_pairs(cycle, method, raw, played, kept):
    found=[]
    for x in played:
        before,after=[x["results"][method+k] for k in ("/before","/candidate")]
        if before["chosen"]==after["chosen"]:
            # Even if the policy id differs, this was not execution of a different plan.
            assert before["req"]==after["req"] and before["suffix"]==after["suffix"]
            continue
        at=raw[x["task"]]["point"]["atoms"]
        found.append(dict(id=f'whole/{cycle}/{x["task"]}',task=x["task"],cycle=cycle,atoms=at,
              **{"from":plan(before["chosen"]),"to":plan(after["chosen"])},
              before=before["req"],after=after["req"],kept=kept,
              current_actor=before["actor"],proposed_actor=after["actor"]))
    return found


class TrialView(View):
    def __init__(self, model, history, cycle, whole):
        self.whole=whole
        super().__init__(model,history,cycle)

    def older(self,q):
        other=super().older(q)
        return other+self.whole.earlier(q,self.cycle) if self.whole is not None else other


def fit(mem, past, fresh, cycle, whole):
    normal,retrieval=suggest(mem,past+fresh,fresh,cycle,"calibrated")
    if whole is None:
        return normal,[]
    used_pairs=sorted({key(r) for r in fresh if r["y"]==2})
    evidence=[r for q in used_pairs for r in whole.earlier(q,cycle)]
    if not evidence:
        return normal,evidence
    return infer_weighted(past+fresh+retrieval["extra"]+evidence,cycle,mem),evidence


def choose(ready,policy,origin,history,mem,cycle,public,whole):
    specs=[packet(r,o,origin,history,mem) for r,o in ready]
    view=TrialView(mem,history,cycle,whole)
    context=[(i,a,policy.at(a)) for i,a in public]
    branches=[view.project(p,r,o["req"]) for p,(r,o) in zip(specs,ready,strict=True)]
    scores=[disagreement(b,[(a,s) for j,a,s in context if j!=p["id"]]) for p,b in zip(specs,branches,strict=True)]
    i=max(range(len(specs)),key=lambda j:(round(scores[j],12),round(specs[j]["information"],12)))
    return dict(chosen=specs[i],available=[p["id"] for p in specs],scores=scores,
                preanswer=branches[i],view_rows=len(public)-1)
