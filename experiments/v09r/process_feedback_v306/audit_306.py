"""Read recorded physical responses, answers, and whole-program choices; never train."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import log,prod,isclose
import gzip
import json

from run_306 import HERE,REPO,description,digest,donor_book,normalize,read_step,restore,study,write,V301
from audit_305 import ShiftTape
from audit_296 import physical,relation


def sensor(raw,t,logged,exclude=None):
    s=read_step(raw["case"],raw["trace"][t])
    if logged:
        assert list(s.signals)==logged["measured"]
        p,q=logged["archive_factors"],logged["recent_factors"]
        ratios=[b/a for a,b in zip(p,q)]
        ratios.append(prod(ratios))
        assert ratios==logged["ratios"]
        assert logged["archive"]==prod(p)
        assert isclose(logged["alternative"],prod(p)*sum(ratios)/len(ratios))
        assert isclose(logged["log_ratio"],log(logged["alternative"]/logged["archive"]),abs_tol=1e-12)
        for bank in ("old_roots","recent_roots"):
            assert logged[bank] and exclude not in logged[bank]
            assert len(set(logged[bank]))==len(logged[bank])
    return s


def inspect(job):
    s,i,source,old,c,donor=job
    with gzip.open(HERE/"run1/data"/f"{s}.json.gz","rt",encoding="utf8") as f:
        z=json.load(f)
    tape=ShiftTape(z)
    replay=study(tape,s,i,source,old,c,donor)
    assert normalize(replay)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.ordered and all(not q for q in tape.by_root.values())
    initial=normalize(description(restore(source,old,c,donor)[0]))
    active=dict.fromkeys(c["arms"],initial)
    q,pay,pending={}, {}, {}
    panels,held=defaultdict(dict),defaultdict(dict)
    book=defaultdict(lambda:defaultdict(Counter))
    paired=defaultdict(Counter)
    example={}
    budget=None
    paid=Counter()
    for e in z["events"]:
        k=e["kind"]
        a,x=e.get("arm","shared"),e.get("case")
        if k=="cycle":
            if budget is not None:
                assert all(paid[a]==budget for a in c["arms"])
            wave=e["wave"]
            paid.clear()
            continue
        result=book[wave][a]
        if k=="budget":
            budget=e["count"]
            result["per_arm_practice_count"]+=budget
        elif k=="joint_only":
            pending[a,x,e["first"]]=e
        elif k=="question":
            root=e["ideation"]["root"]
            assert root in e["window"] and root not in e["models"]["support"]
            assert e["slot"]==paid[a]
            if e["isolates"]:
                assert pending[a,root,e["ideation"]["first"]]["regression"]
            q[a]=e
        elif k=="observed":
            before,r=q.pop(a),pay.pop(a)
            assert before["ideation"]==e["ideation"]
            loc,act,t=before["location"]
            m=e["process"]
            x=r["case"]
            meas=sensor(r,t,m,x)
            assert [list(meas.x),meas.action,meas.time]==[loc,act,t]
            assert e["step"]==normalize(asdict(meas))
            paid[a]+=1
            result["paid"]+=1
            group="hi" if z["worlds"][str(x)]["intake"]>=2 else "lo"
            result["question_changed"]+=e["ideation"]!=before["old_question"]
            result["failure_generated_isolation"]+=before["isolates"]
            result["observed_changed_opening"]+=e["proposal"]["action"]!=before["proposal"]["action"]
            result["observed_changed_continuation_intent"]+=e["proposal"]["continue_"]!=before["proposal"]["continue_"]
            if e["earlier_pair"] is not None:
                u=pending.pop((a,x,e["ideation"]["first"]))
                assert (u["actual"],u["second"])==(e["earlier_pair"]["ending"],e["earlier_pair"]["action"])
                result["real_joined_comparison"]+=1
                if u["regression"]:
                    kept=not bool(u["original"]&~e["fact"]["ending"])
                    result["past_loss_first_preserved"]+=kept
                    result["past_loss_first_already_lost"]+=not kept
            if m:
                result["process_answer_"+group]+=1
                result["archive_sensor_nll_"+group]-=log(m["archive"])
                result["alternative_sensor_nll_"+group]-=log(m["alternative"])
                best=max(m["ratios"])
                first=m["which"][m["ratios"].index(best)]
                answer=first if best>1. else "archive"
                result["best_component_"+group+"_"+answer]+=1
            u=e["comparison"]
            contrast=before["models"]
            if a=="ending":
                y=e["fact"]["ending"]
                expected=(contrast["old"][y],contrast["recent"][y]) if contrast["old"] else None
            else:
                expected=(m["archive"],m["alternative"]) if m else None
            assert (None if u is None else (u["inherited_probability"],u["recent_probability"]))==expected
            if u:
                assert (u["root"],u["key"],u["x"])==(x,contrast["key"],contrast["x"])
                result["comparable_answers"]+=1
        elif k=="run":
            physical(e,z["worlds"][str(x)])
            role=e["role"]
            if role.startswith("held_"):
                held[wave,x][a]=e
            else:
                for arm in c["arms"] if a=="shared" else (a,):
                    book[wave][arm]["learning_and_verifying_steps"]+=len(e["trace"])
                    book[wave][arm]["learning_and_verifying_runs"]+=1
            if role in ("probe_open","probe_tail"):
                pay[a]=e
            if role.startswith("panel_"):
                panels[wave,a].setdefault(role[6:],[]).append(e)
            for v in e.get("decisions",()):
                if "process" not in v:
                    continue
                t=v["tick"]
                sensor(e,t-1,v["process"],x)
                assert v["frame"]["measured"][:3]==v["process"]["measured"]
                assert e["trace"][t]["at"]["action"]==v["action"]
                result[role+"_arrival"]+=1
                result[role+"_revised_action"]+=v["without_immediate"]!=v["action"]
        elif k=="programs":
            assert e["actors"]["current"]==active[a]
            panels[wave,a]["actors"]=e["actors"]
        elif k=="adopt":
            a_panel=panels[wave,a]
            verdict=e["decision"]
            actual={p:q for p,q in a_panel.items() if p!="actors"}
            assert verdict["profiles"]=={p:[r["result"] for r in q] for p,q in actual.items()}
            assert verdict["steps"]=={p:sum(len(r["trace"]) for r in q) for p,q in actual.items()}
            assert e["chosen"]==a_panel["actors"][verdict["role"]]
            active[a]=e["chosen"]
            result["selected_"+verdict["role"]]+=1
    assert active==z["final"] and not q and not pay and all(paid[a]==budget for a in c["arms"])
    for (wave,x),arms in held.items():
        group="hi" if z["worlds"][str(x)]["intake"]>=2 else "lo"
        v=paired[wave]
        for a in ("shared",*c["arms"],"ablation"):
            r=arms[a]
            v[a+"_n_"+group]+=1
            v[a+"_both_"+group]+=r["result"]==3
            v[a+"_vs_anchor_"+group+"_"+relation(r["result"],arms["shared"]["result"])]+=1
            v[a+"_vs_ending_"+group+"_"+relation(r["result"],arms["ending"]["result"])]+=1
        r,b=arms["live"],arms["ablation"]
        j=next((h for h in r.get("decisions",()) if "process" in h),None)
        p=next((h for h in b.get("decisions",()) if "process" in h),None)
        assert (j is None)==(p is None)
        v["matching_receipt_"+group]+=j is not None
        changed=j is not None and j["action"]!=p["action"]
        outcome=relation(r["result"],b["result"])
        v["same_memory_"+group+"_"+outcome]+=1
        v["same_memory_"+group+"_changed"]+=changed
        if not changed:
            assert r["trace"]==b["trace"]
        else:
            t=j["tick"]
            assert r["trace"][:t]==b["trace"][:t]
            assert (j["process"],j["frame"],j["without_immediate"])==(p["process"],p["frame"],p["action"])
            example.setdefault(outcome,dict(seed=s,case=x,wave=wave,group=group,
                             live=r["result"],control=b["result"],live_read=j,control_read=p))
    return dict(seed=s,by_wave=dict(book),pairs=dict(paired),examples=example,totals=z["totals"],worlds=tape.count)


def main():
    out=HERE/"analysis2"
    out.mkdir()
    m=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/f)==h for f,h in m["inputs"].items())
    c,prior,src=m["contract"],m["prior"],m["sources"]
    catalog=json.loads((V301/"run1/start.json").read_bytes())["prior"]
    donors={x:donor_book(catalog,x) for x in {r["ancestor"] for r in prior}}
    jobs=[(c["seed_start"]+i,i,src[r["source"]],r,c,donors[r["ancestor"]]) for i,r in enumerate(prior)]
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{j[0]}.json.gz" for j in jobs}
    joined=defaultdict(lambda:defaultdict(Counter))
    pairs=defaultdict(Counter)
    totals,worlds=Counter(),Counter()
    lives=[]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for r in pool.map(inspect,jobs):
            totals.update(r["totals"])
            worlds.update(r["worlds"])
            for w,lanes in r["by_wave"].items():
                for a,counts in lanes.items():
                    joined[w][a].update(counts)
            for w,counts in r["pairs"].items():
                pairs[w].update(counts)
            lives.append(r)
            if len(lives)%30==0:
                print(len(lives),"lifetimes checked",flush=True)
    assert totals==end["totals"]
    summary=dict(lives=len(lives),totals=totals,arms=joined,pairs=pairs,worlds=worlds,inputs=len(m["inputs"]))
    write(out/"summary.json",summary)
    write(out/"per_life.json",lives)


if __name__=="__main__":
    main()
