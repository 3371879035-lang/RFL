"""Recount physical prefixes, prospective answers, and actual whole-policy decisions."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import log
import gzip
import json

from run_307 import C,HERE,OUT,REPO,V306,Memory,Paired,Reading,candidates,digest,fact,new_facts,nominate,normalize,prior_of,question,select,write
from audit_296 import physical,relation


def read(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return json.load(stream)


def prior_events(z):
    for e in z["events"]:
        if e["kind"]=="cycle" and e["wave"]>0:
            return
        if e["kind"]=="run" and (e["role"]=="ordinary_basis" or e["arm"]=="live" and
                               e["role"] in ("ordinary_live","probe_open","probe_tail")):
            yield from new_facts(e)


def observe_pair(a,b,ma,mb):
    dif=relation(a["result"],b["result"])
    ma[mb+"_"+dif]+=1
    ma[mb+"_same_trace"]+=a["trace"]==b["trace"]
    return dif


def check(job):
    i,s,old=job
    z=read(OUT/"data"/f"{s}.json.gz")
    assert (z["index"],z["seed"],z["previous_seed"])==(i,s,old)
    source=read(V306/"run1/data"/f"{old}.json.gz")
    prior=prior_of(prior_events(source))
    current=dict.fromkeys(C["arms"],source["final"]["live"])
    book={a:Memory(prior,C,a=="scope") for a in C["arms"]}
    counts=Counter()
    waves={}
    witnesses={}
    for e in z["events"]:
        k=e["kind"]
        a=e.get("arm")
        if k=="cycle":
            if waves:
                assert all(v==budget for v in spent.values())
            w=e["wave"]
            assert e["world"]==C["worlds"][w]
            stat={a:Counter() for a in (*C["arms"],"held")}
            waves[w]=stat
            ordinary={a:{} for a in C["arms"]}
            panels,held=defaultdict(dict),defaultdict(dict)
            programs={}
            spent=Counter(dict.fromkeys(C["arms"],0))
            queries={}
            trials={}
        elif k=="budget":
            menu={a:{r:candidates(q) for r,q in runs.items() if candidates(q)}
                  for a,runs in ordinary.items()}
            budget=e["each"]
            assert budget==min(C["questions_each"],*map(len,menu.values()))
        elif k=="run":
            r=e["case"]; role=e["role"]
            physical(e,z["worlds"][str(r)])
            counts["episodes"]+=1
            counts["steps"]+=len(e["trace"])
            counts[a+":"+role]+=1
            if role=="ordinary":
                ordinary[a][r]=e
                book[a].receive(e)
            elif role.startswith("contrast"):
                trials[a,role]=e
            elif role.startswith("panel"):
                panels[a].setdefault(role.removeprefix("panel_"),[]).append(e)
            elif role=="held":
                held[r][a]=e
                if len(held[r])==4:
                    v=held[r]
                    high=z["worlds"][str(r)]["intake"]>=2
                    group="hi" if high else "lo"
                    p=stat["held"]
                    p[group+"_n"]+=1
                    for lane in v:
                        p[group+"_"+lane+"_both"]+=v[lane]["result"]==3
                    observe_pair(v["scope"],v["flat"],p,group+"_scope_vs_flat")
                    observe_pair(v["scope"],v["anchor"],p,group+"_scope_vs_anchor")
                    observe_pair(v["flat"],v["anchor"],p,group+"_flat_vs_anchor")
                    name=observe_pair(v["scope"],v["same_moves_ungated"],p,group+"_scope_vs_ungated")
                    if v["scope"]["trace"]!=v["same_moves_ungated"]["trace"]:
                        witnesses.setdefault(f"held_gate_{name}",dict(seed=s,wave=w,case=r,
                            scope=v["scope"]["result"],ungated=v["same_moves_ungated"]["result"],
                            scope_edits=v["scope"]["edits"],ungated_edits=v["same_moves_ungated"]["edits"]))
            if role!="held":
                stat[a]["learning_and_checking_steps"]+=len(e["trace"])
        elif k=="question":
            q={x:y for x,y in e.items() if x not in ("kind","arm")}
            readout=book[a].reading()
            assert normalize(question(readout,menu[a]))==q
            ctl=Reading(prior,tuple(f for rows in tuple(book[a].facts.values())[-C["recent_roots"]:] for f in rows),False)
            ref=question(ctl,menu[a])
            r,t,g=q["root"],q["tick"],q["target"]
            menu[a].pop(r)
            stat[a]["questions"]+=1
            different=any(q[x]!=ref[x] for x in ("root","tick","target","alternate"))
            stat[a]["scope_changed_question"]+=different
            stat[a]["scope_changed_actual_prescription"]+=(q["alternate"]!=q["flat"]
                and q["choices"][str(q["alternate"])][2]>0. and bool(readout.local))
            for item in q["conjectures"]:
                h=item["idea"]
                stat[a]["axes_"+str(h["cut"]["axis"])]+=1
                assert len(h["support"])>=2
                assert set(h["support"])<=set(book[a].facts)
                assert item["applies"]==bool(q["x"][-1]&g and
                    int(2*q["x"][h["cut"]["axis"]]>h["cut"]["twice"])==h["side"])
            queries[a]=(q,different)
        elif k=="answer":
            q,different=queries.pop(a)
            r,t,g=q["root"],q["tick"],q["target"]
            ref,alt=(trials.pop((a,j)) for j in ("contrast_old","contrast_new"))
            assert ordinary[a][r]["trace"][:t]==ref["trace"][:t]==alt["trace"][:t]
            assert ref["case"]==alt["case"]==e["root"]==r
            u,v=[fact(r,x["trace"][t]) for x in (ref,alt)]
            assert (u.action,v.action)==(q["original"],q["alternate"]) and list(u.x)==q["x"]==list(v.x)
            p=Paired(u.x,u,v,(ref["result"],alt["result"]))
            assert e["paired"]==normalize(asdict(p)) and u.x[-1]&g
            # At this exact prefix, the alternate action was not the ordinary action and
            # this root has no prior controlled trial. Only the new leg scores predictions.
            y=bool(v.lost&g)
            for j,key in enumerate(("old","flat","scoped")):
                probability=q["trial_forecast"][j]
                stat[a]["new_answer_"+key+"_nll"]-=log(probability if y else 1.-probability)
            stat[a]["paired_"+relation(alt["result"],ref["result"])]+=1
            prevent=bool(u.lost&g and not v.lost&g)
            kept=prevent and bool(alt["result"]&g)
            stat[a]["prevented_next_loss"]+=prevent
            stat[a]["target_preserved_at_end"]+=kept
            stat[a]["target_preserved_with_no_other_loss"]+=kept and p.outcome==1
            if prevent and p.outcome==1:
                key="true_pair_new_scope" if different else "true_pair_"+a
                witnesses.setdefault(key,dict(seed=s,wave=w,question=q,answer=e["paired"]))
            if prevent and not kept:
                witnesses.setdefault("true_pair_local_success_not_retained",
                                     dict(seed=s,wave=w,question=q,answer=e["paired"]))
            book[a].pairs.append(p)
            book[a].receive(ref)
            book[a].receive(alt)
            spent[a]+=1
        elif k=="programs":
            programs[a]=e["actors"]
            assert e["actors"]["current"]==current[a]
            moves=nominate(book[a].reading(),book[a].pairs,book[a].scope)
            expected=dict(parent=current[a],moves=list(map(lambda m:normalize(asdict(m)),moves)),ungated=False)
            assert e["actors"].get("draft")== (expected if moves else None)
            stat[a]["whole_drafts"]+=bool(moves)
            stat[a]["scoped_moves"]+=sum(x.idea.cut is not None for x in moves)
            stat[a]["whole_scoped_drafts"]+=any(x.idea.cut is not None for x in moves)
        elif k=="adopt":
            y=panels[a]
            profiles={role:tuple(r["result"] for r in q) for role,q in y.items()}
            steps={role:sum(len(r["trace"]) for r in q) for role,q in y.items()}
            assert normalize(select(profiles,steps,e["decision"]["priority"]))==e["decision"]
            choice=e["decision"]["role"]
            stat[a]["selected_"+choice]+=1
            if choice=="draft":
                stat[a]["selected_draft_with_learned_scope"]+=any(x["idea"]["cut"] is not None for x in programs[a]["draft"]["moves"])
                witnesses.setdefault("whole_selected_"+a,dict(seed=s,wave=w,choice=e,first_changed=next(
                    (dict(root=u["case"],old=u["result"],new=v["result"],edits=v["edits"]) for u,v in
                     zip(y["current"],y["draft"]) if u["result"]!=v["result"]),None)))
            assert e["chosen"]==programs[a][choice]
            current[a]=e["chosen"]
            for q,v in zip(y["current"],y.get("draft",())):
                if v["edits"]:
                    t=v["edits"][0]["tick"]
                    assert q["trace"][:t]==v["trace"][:t]
                    assert q["trace"][t]["at"]["action"]==v["edits"][0]["prior"]
                    assert v["trace"][t]["at"]["action"]==v["edits"][0]["action"]
    assert all(v==budget for v in spent.values()) and z["counts"]==counts and current==z["final"]
    return dict(seed=s,counts=counts,waves=waves,witnesses=witnesses)


def main():
    out=HERE/"analysis1"
    out.mkdir()
    m=json.loads((OUT/"start.json").read_bytes())
    end=json.loads((OUT/"exit.json").read_bytes())
    assert end["code"]==end["parameter_updates"]==0
    assert all(digest(REPO/q)==v for q,v in m["inputs"].items())
    total=Counter()
    summary=defaultdict(lambda:defaultdict(Counter))
    rows=[]
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for row in pool.map(check,m["seeds"]):
            total.update(row["counts"])
            for stage,arms in row["waves"].items():
                for a,t in arms.items():
                    summary[stage][a].update(t)
            rows.append(row)
    assert total==end["totals"]
    write(out/"summary.json",dict(lives=len(rows),inputs=len(m["inputs"]),totals=total,waves=summary))
    write(out/"per_life.json",rows)


if __name__=="__main__":
    main()
