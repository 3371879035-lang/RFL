"""Recount real action and option pairings without running any simulator again."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from run_310 import (C,OLD309,REPO,HERE,V309,OUT,Contrast,Credit,EntryCredit,MENU,PASS,
                     allocate,digest,empty_memory,entry_view,missing,normalize,openings,
                     read,roots_for,rr,select,view,write)
from audit_296 import physical,relation


def row_edits(raw,models):
    trace=None
    for e in raw["edits"]:
        t=e["tick"]
        assert raw["trace"][t]["at"]["action"]==e["action"]
        if e.get("reopen"):
            if trace is None:
                trace=rr(raw).trace
            v=entry_view(trace[t].at.x,trace[:t],e)
            for proof in e["reopen"]:
                known=models[proof["token"]].read(v,proof["proposal"],e["goal"])
                assert normalize(known)==proof["receipt"] and known[0]==proof["choice"]
                assert proof["action"]==(e["prior"] if known[0]==PASS else known[0])
        for proof in e.get("revisions",()):
            if proof["token"] in models:
                known=models[proof["token"]].read(view(e),proof["proposal"],e["goal"])
                assert normalize(known)==proof["receipt"] and known[0]==proof["action"]


def unpack_answer(trials,base,question,which):
    site=question[which]
    menu=MENU if which=="early" else MENU[:4]
    m,t,token=site["proposal"],site["tick"],site["token"]
    actual={m:base}
    for e in trials:
        assert e["case"]==base["case"] and e["trace"][:t]==base["trace"][:t]
        used=next(v for v in e["edits"] if v.get("cut"))
        a=used["cut"]["choice"]
        assert used["tick"]==t and used["token"]==token and used["kind"]==site["kind"] and a not in actual
        assert e["trace"][t]["at"]["action"]==(site["base_action"] if a==PASS else a)
        if which=="early":
            later=[v for v in e["edits"] if v.get("token")==token and v["kind"]=="follow"]
            if a==PASS:
                assert not later
            else:
                assert all(v["state"][-1]==a and v["tick"]>t for v in later)
        actual[a]=e
    assert set(actual)==set(menu)
    values=[actual[a]["result"] for a in menu]
    rows=[Contrast(base["case"],site["goal"],m,a,site["view"],values[m],v)
          for a,v in enumerate(values) if a!=m]
    return values,rows,actual


def hold_pair(held,choices,stat,witness,s,w,r):
    f=held["adaptive"]
    for n,raw in held.items():
        stat["both_"+n]+=raw["result"]==3
    stat["held"]+=1
    for n in ("planned","late","proposal","inherited","installed"):
        b=held[n]
        k="adaptive_vs_"+n
        rel=relation(f["result"],b["result"])
        stat[k+"_"+rel]+=1
        if f["trace"]!=b["trace"]:
            stat[k+"_different_trace"]+=1
            t=next(j for j,(u,v) in enumerate(zip(f["trace"],b["trace"])) if u!=v)
            if n in ("planned","late","proposal"):
                witness.setdefault("held_"+n+"_"+rel,dict(seed=s,wave=w,case=r,tick=t,
                    adaptive=f["result"],control=b["result"],
                    adaptive_edits=[e for e in f["edits"] if e["tick"]<=t],
                    control_edits=[e for e in b["edits"] if e["tick"]<=t]))
    for n in ("planned","adaptive"):
        for e in held[n]["edits"]:
            for p in e.get("reopen",()):
                if p["token"]==choices[n]:
                    stat["actual_entry_change_"+n]+=1
                    stat["actual_bypass_"+n]+=p["choice"]==PASS
                    stat["actual_other_entry_"+n]+=p["choice"]!=PASS


def check(job):
    i,s=job
    z=read(OUT/"data"/f"{s}.json.gz")
    before=read(V309/"run1/data"/f"{OLD309['seed_start']+i}.json.gz")
    assert (z["seed"],z["index"],z["source_seed"])==(s,i,before["seed"])
    current=before["final"]
    proposal=f"{before['seed']}:{len(OLD309['worlds'])-1}:own"
    memory=empty_memory()
    known={}
    by_wave={}
    witnesses={}
    costs=Counter()
    for e in z["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            assert (e["current"],e["proposal"],e["world"])==(current,proposal,C["worlds"][w])
            by_wave[w]=stat=Counter()
            raw,ordinary={},{}
            panels,held=defaultdict(list),defaultdict(dict)
            trials=[]
        elif k=="run":
            r=e["case"]
            role=e["role"]
            physical(e,z["worlds"][str(r)])
            row_edits(e,known)
            costs.update({"episodes":1,"steps":len(e["trace"]),role:1})
            stat["verify_steps" if role.startswith("panel_") else
                 "held_steps" if role.startswith("held_") else "practice_steps"]+=len(e["trace"])
            if role=="ordinary":
                ordinary[r]=e
                if proposal==current:
                    raw[r]=e
                stat["new_entry_policy_used_in_ordinary"]+=any(p["token"]==current for v in e["edits"] for p in v.get("reopen",()))
                stat["V309_current_revision_fired"]+=any(p["token"]==before["final"] for v in e["edits"] for p in v.get("revisions",()))
            elif role=="proposal_practice":
                raw[r]=e
            elif role.startswith("trial_"):
                trials.append(e)
            elif role.startswith("panel_"):
                panels[role[6:]].append(e)
            elif role.startswith("held_"):
                h=held[r]
                h[role[5:]]=e
                if len(h)==6:
                    hold_pair(h,choices,stat,witnesses,s,w,r)
        elif k=="questions":
            options={r:q for r,b in raw.items() if (q:=openings(b,ordinary[r]))}
            order=roots_for(options,C["question_roots"],s+w)
            by_case={r:options[r] for r in order}
            limit=min(len(order),C["reopen_each"])
            assert list(order)==e["order"] and e["queries"]==normalize(list(by_case.values()))
            assert (e["planned"],e["early_each"])==(list(order[:limit]),limit)
            observed={}
            stat["questions"]+=len(order)
        elif k=="late_answer":
            r=e["root"]
            q=by_case[r]
            y,rows=unpack_answer(trials,raw[r],q,"late")[:2] if q["late"] else (None,[])
            assert y==e["outcomes"] and normalize(list(map(asdict,rows)))==e["rows"]
            assert len(trials)==(3 if q["late"] else 0)
            trials.clear()
            memory["late"].extend(rows)
            m=missing(q["wanted"],y)
            assert m==e["missing"]
            observed[r]=m
            stat["late_no_site"]+=m is None
            stat["late_unresolved"]+=m is not None and m>0
            stat["late_resolved"]+=m==0
        elif k=="allocation":
            planned,adaptive=allocate(order,observed,limit)
            assert (list(planned),list(adaptive))==(e["planned"],e["adaptive"])
            stat["adapted_allocation"]+=planned!=adaptive
            stat["adaptive_added_root"]+=len(set(adaptive)-set(planned))
        elif k=="early_answer":
            r=e["root"]
            q=by_case[r]
            y,rows,actual=unpack_answer(trials,raw[r],q,"early")
            lanes=tuple(n for n,seq in (("planned",planned),("adaptive",adaptive)) if r in seq)
            assert len(trials)==4 and list(lanes)==e["lanes"]
            late_gap=observed[r]
            after=missing(q["wanted"],y)
            assert y==e["outcomes"] and after==e["missing"] and normalize(list(map(asdict,rows)))==e["rows"]
            steps=sum(len(p["trace"]) for p in trials)
            trials.clear()
            recovered=late_gap is not None and late_gap>0 and after==0
            default=q["early"]["base_action"]
            same_cut=q["early"]["tick"]
            assert actual[PASS]["trace"][:same_cut+1]==actual[default]["trace"][:same_cut+1]
            stat["early_physical_menu"]+=1
            stat["same_entry_action_different_result"]+=y[PASS]!=y[default]
            stat["early_after_late_failure_solved"]+=recovered
            stat["early_solved_with_no_late_site"]+=late_gap is None and after==0
            if recovered:
                example=dict(seed=s,wave=w,question=q,late_missing=late_gap,early_outcomes=y,lanes=lanes)
                witnesses.setdefault("early_solved",example)
                if "adaptive" in lanes and "planned" not in lanes:
                    witnesses.setdefault("new_adaptive_question",example)
                if missing(q["wanted"],[y[PASS]])>0:
                    witnesses.setdefault("new_entry_needed",example)
            if y[PASS]!=y[default]:
                witnesses.setdefault("same_action_other_route",dict(seed=s,wave=w,question=q,
                                           on=y[default],bypass=y[PASS],early_outcomes=y))
            for n in lanes:
                memory[n].extend(rows)
                stat[n+"_queries"]+=1
                stat[n+"_trial_cost"]+=steps
                stat[n+"_solved"]+=after==0
                stat[n+"_solved_after_late_failure"]+=recovered
                stat[n+"_unresolved_roots_in_quota"]+=late_gap is not None and late_gap>0
        elif k=="models":
            assert trials==[] and len(observed)==len(order)
            choices=e["choices"]
            assert (choices["current"],choices["proposal"])==(current,proposal)
            for n in ("late","planned","adaptive"):
                q=(Credit if n=="late" else EntryCredit)(memory[n],C["neighbors"])
                assert q.describe()==e["readouts"][n]
                known[choices[n]]=q
                stat["supported_"+n]+=q.radius>=0
            assert stat["planned_queries"]==stat["adaptive_queries"]==limit
        elif k=="adopt":
            verdict=e["decision"]
            a={n:tuple(p["result"] for p in q) for n,q in panels.items()}
            b={n:sum(len(p["trace"]) for p in q) for n,q in panels.items()}
            assert normalize(select(a,b,verdict["priority"]))==verdict
            chosen=verdict["role"]
            current=choices[chosen]
            assert current==e["chosen"]
            stat["retained_"+chosen]+=1
            if chosen in memory:
                proposal=current
                memory=empty_memory()
                witnesses["retain_"+chosen]=dict(seed=s,wave=w,choice=e,
                    changes=[dict(root=r["case"],outcome=r["result"],baseline=p["result"],edits=r["edits"])
                             for p,r in zip(panels["current"],panels[chosen]) if r["result"]!=p["result"]])
    assert costs==z["counts"] and current==z["final"]
    return dict(seed=s,counts=costs,phases=by_wave,witnesses=witnesses)


def main():
    dest=HERE/"analysis2"
    dest.mkdir()
    meta=json.loads((OUT/"start.json").read_bytes())
    end=json.loads((OUT/"exit.json").read_bytes())
    assert end["code"]==end["parameter_updates"]==0 and all(digest(REPO/p)==h for p,h in meta["inputs"].items())
    phases=defaultdict(Counter)
    overall=Counter()
    rows=[]
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for r in pool.map(check,meta["seeds"]):
            rows.append(r)
            overall.update(r["counts"])
            for w,stats in r["phases"].items():
                phases[w].update(stats)
    assert overall==end["totals"]
    write(dest/"summary.json",dict(lives=len(rows),inputs=len(meta["inputs"]),totals=overall,phases=phases))
    write(dest/"per_life.json",rows)


if __name__=="__main__":
    main()
