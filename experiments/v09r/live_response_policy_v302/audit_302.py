"""Check the real first action, its measured response, and only then the new decision."""
from collections import Counter,defaultdict,deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json

from run_302 import (HERE,REPO,digest,donor_book,enrolled,normalize,offered,rr,snapshot,study,write)
from audit_296 import physical,relation
from rfl_live_response import Responder
from rfl_sequences import Program


class TraceSession:
    def __init__(self,raw,program,ordered):
        self.raw,self.program,self.ordered=raw,program,ordered
        self.journal=[]

    def finish(self):
        assert self.ordered.popleft() is self.raw
        q=rr(self.raw)
        plan=None
        for i,p in enumerate(q.trace):
            a=p.at
            before=q.trace[:i]
            if isinstance(self.program,Responder):
                b,e=self.program.decide(a.t,a.x,a.base,before,plan)
                if e is not None:
                    if e["kind"]=="opening":
                        plan=e["planned"]
                    self.journal.append(e)
            elif isinstance(self.program,Program):
                b=self.program.action(a.t,a.x,a.base,before)
            else:
                b=self.program.action(a.t,a.x,a.base)
            assert a.action==b
        return q


class TraceArena:
    def __init__(self,raw):
        self.worlds=raw["worlds"]
        self.ordered=deque(e for e in raw["events"] if e["kind"]=="run")
        self.by_root=defaultdict(deque)
        for e in self.ordered:
            self.by_root[e["case"]].append(e)

    def allocate(self,offset,n,zone):
        q=tuple(range(offset,offset+n))
        assert all(str(x) in self.worlds for x in q)
        return q

    def session(self,root,actor):
        return TraceSession(self.by_root[root].popleft(),actor,self.ordered)


def journal(raw):
    records=raw.get("decisions",[])
    if not records:
        return None
    first=records[0]
    t=first["tick"]
    assert first["kind"]=="opening" and raw["trace"][t]["at"]["action"]==first["action"]
    if len(records)==1:
        assert len(raw["trace"])==t+1
        return None
    assert len(records)==2
    reply=records[1]
    assert reply["kind"]=="reaction" and reply["tick"]==t+1 and raw["trace"][t+1]["at"]["action"]==reply["action"]
    last,here=raw["trace"][t],raw["trace"][t+1]
    seen=reply["seen"]
    assert seen["first"]==first["opening"] and seen["current"]==here["at"]["x"]
    assert seen["measured"]==[last["made"],last["heat"]-last["at"]["x"][1],int(last["damaged"]),int(last["missed"])]
    assert (reply["intent"]["action"] if reply["intent"]["action"] is not None else reply["base"])==reply["action"]
    if reply["mode"]=="plan":
        assert reply["intent"]==first["planned"]
    else:
        assert first["planned"] is None
    return reply


def inspect(job):
    seed,i,source,prior,c,donor=job
    with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
        z=json.load(f)
    assert (z["seed"],z["index"],z["earlier_seed"])==(seed,i,prior["previous_seed"])
    tape=TraceArena(z)
    re=study(tape,seed,i,source,prior,c,donor)
    assert normalize(re)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.ordered and all(not d for d in tape.by_root.values())
    _,first=enrolled(source,prior,c,donor)
    ordinary,frames,answers,pending,books={},{},{},{},{}
    shared=Counter()
    arms={a:Counter() for a in c["arms"]}
    held=defaultdict(dict)
    choices=defaultdict(dict)
    examples={}
    for e in z["events"]:
        kind=e["kind"]
        a=e.get("arm","shared")
        x=e.get("case")
        if kind=="run":
            physical(e,z["worlds"][str(x)])
            role=e["role"]
            q=journal(e)
            if q:
                assert set(q["intent"]["nearest"])<=set(books)
            if role.startswith("held"):
                held[x][a,role]=e,q
            else:
                for g in (arms.values() if a=="shared" else (arms[a],)):
                    g["learning_steps"]+=len(e["trace"])
                    if role.startswith("ordinary"):
                        for b in c["step_landmarks"]:
                            g[f"ordinary_both_by_{b}"]+=e["result"]==3 and g["learning_steps"]<=b
            if role=="ordinary_probe":
                ordinary[x]=e
                f=offered(first,e)
                if f:
                    frames[x]=f
            elif role.startswith("branch_"):
                t=frames[x].first.tick+1
                action=int(role.split("_")[1])
                assert e["trace"][:t]==ordinary[x]["trace"][:t] and e["trace"][t]["at"]["action"]==action
                assert e["trace"][t]["at"]["x"]==ordinary[x]["trace"][t]["at"]["x"]
                answers[x,action]=e["result"]
            elif role=="ordinary_after":
                arms[a]["deployed_second_changes"]+=bool(q and q["action"]!=q["base"])
        elif kind=="budget":
            assert set(frames)==set(e["sites"])
            shared["physically_reached"]+=len(frames)
            shared["budget"]+=e["count"]
            allowance=e["count"]
        elif kind=="question":
            assert e["frame"]==normalize(asdict(frames[x])) and x in e["window"] and x not in books
            assert e["slot"]==len(books)
            f=e["forecasts"]
            assert all(set(q["nearest"])<=set(books) for q in f.values())
            shared["question_reordered"]+=x!=e["matched_aside_first"]
            shared["question_state_live_disagree"]+=f["state"]["action"]!=f["live"]["action"]
            pending[x]=e
        elif kind=="observed":
            q=pending.pop(x)
            r=e["reply"]
            y=ordinary[x]["result"]
            native=frames[x].base_action
            assert r["frame"]==q["frame"] and r["follow_result"]==y
            assert r["alternatives"]==[y if i==native else answers[x,i] for i in range(4)]
            for i,v in enumerate(r["alternatives"]):
                if i!=native:
                    shared["physical_alternative_"+relation(v,y)]+=1
            assert all(k in {str(v) for v in q["window"] if v!=x and v not in books}
                       for k in e["changed_other_reached"])
            shared["evidence_changes_elsewhere"]+=bool(e["changed_other_reached"])
            shared["changed_later_readouts"]+=len(e["changed_other_reached"])
            books[x]=r
        elif kind=="selection":
            p=e["decision"]
            choices[a][e["phase"]]=p
            arms[a][e["phase"]+"_"+p["role"]]+=1
            w=p["profiles"]["current"]
            members={k for k,v in p["profiles"].items() if v!=w and all(x&y==y for x,y in zip(v,w,strict=True))}
            assert members==set(p["admissible"])
    assert not pending and len(books)==allowance
    assert set(ordinary).isdisjoint(held)
    for a,g in arms.items():
        g["retained"]=choices[a]["whole"]["role"]=="new" and choices[a]["recheck"]["role"]=="current"
    for x,cell in held.items():
        h=cell["shared","held_first"][0]
        base_y=h["result"]
        shared["first_only_both"]+=base_y==3
        shared["incumbent_both"]+=cell["shared","held_incumbent"][0]["result"]==3
        for a,g in arms.items():
            actor,q=cell[a,"held_proposal"]
            live,d=cell[a,"held_live"]
            if q:
                t=q["tick"]
                assert h["trace"][:t]==actor["trace"][:t]
                assert h["trace"][t]["at"]["action"]==q["base"]
                if actor["trace"]==h["trace"]:
                    assert actor["result"]==base_y
                g["held_common_reaction_available"]+=1
                g["held_extra_change"]+=q["action"]!=q["base"]
            else:
                assert actor["trace"]==h["trace"]
            g["draft_both"]+=actor["result"]==3
            g["draft_vs_first_"+relation(actor["result"],base_y)]+=1
            g["live_both"]+=live["result"]==3
            if g["retained"]:
                assert live["trace"]==actor["trace"]
                g["retained_real_response_change"]+=bool(d and d["action"]!=d["base"])
            for other in c["arms"]:
                v1,w=cell[other,"held_proposal"]
                assert bool(q)==bool(w)
                if q:
                    assert q["seen"]==w["seen"]
                    end=relation(actor["result"],v1["result"])
                    if q["action"]!=w["action"]:
                        g["draft_diff_"+other]+=1
                        g["draft_diff_"+other+"_"+end]+=1
                        if g["retained"] and end!="same":
                            id=(a,other,end)
                            examples.setdefault(id,dict(arm=a,other=other,result=end,case=x,first_only=base_y,
                                final=actor["result"],compared=v1["result"],same_observed_response=q["seen"],decision=q,
                                other_decision=w,evidence=[books[z] for z in q["intent"]["nearest"]],
                                whole=choices[a]["whole"],recheck=choices[a]["recheck"]))
                else:
                    assert actor["result"]==v1["result"]
                g["live_vs_"+other+"_"+relation(live["result"],cell[other,"held_live"][0]["result"])]+=1
    return dict(seed=seed,index=i,source=z["source"],shared=shared,arms=arms,
                examples=list(examples.values()),totals=z["totals"])


def main():
    out=HERE/"analysis1"
    out.mkdir()
    m=json.loads((HERE/"run1/start.json").read_bytes())
    x=json.loads((HERE/"run1/exit.json").read_bytes())
    c=m["contract"]
    assert x["code"]==x["parameter_updates"]==0 and x["unchanged"]
    assert all(digest(REPO/p)==h for p,h in m["inputs"].items())
    source,prior,catalog,_,_=snapshot(c)
    assert source==m["sources"] and normalize(prior)==m["prior"]
    donors={a:donor_book(catalog,a) for a in {r["ancestor"] for r in prior}}
    jobs=[(c["seed_start"]+i,i,source[r["source"]],r,c,donors[r["ancestor"]]) for i,r in enumerate(prior)]
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{j[0]}.json.gz" for j in jobs}
    total,shared=Counter(),Counter()
    arms=defaultdict(Counter)
    rows=[]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for row in pool.map(inspect,jobs):
            total.update(row.pop("totals"))
            shared.update(row["shared"])
            for a,g in row["arms"].items():
                arms[a].update(g)
            rows.append(row)
            if len(rows)%30==0:
                print(len(rows),"lives physically checked",flush=True)
    assert total==x["totals"]
    summary=dict(lives=len(rows),shared=shared,arms=arms,totals=total)
    write(out/"summary.json",summary)
    write(out/"per_life.json",rows)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
