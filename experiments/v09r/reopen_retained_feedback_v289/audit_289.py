"""Rebuild action/lineage choices from actual completed receipts, without simulator calls."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import gzip
import json

from run_289 import HERE,REPO,digest,enrol,follow,write
from audit_286 import Recorded,physical,encode,on_first,label


class LogArena(Recorded):
    def __init__(self,journal,worlds):
        super().__init__(journal)
        self.worlds=worlds

    def allocate(self,offset,n,zone):
        ids=tuple(range(offset,offset+n))
        assert all(str(i) in self.worlds for i in ids)
        return ids


def strict(a,b):
    bits=tuple(zip(a,b,strict=True))
    return any(x!=y for x,y in bits) and all(not(y&~x) for x,y in bits)


def inspect(z,c):
    seed=z["seed"]
    arms=c["arms"]
    totals={a:Counter() for a in ("enrol",*arms)}
    sources=[e for row in z["enrol"] for e in row["record"]["feedback"]["events"]]
    boot=LogArena(sources,z["worlds"])
    en,base,link,cache=enrol(boot,seed,c)
    assert encode(en)==z["enrol"] and not boot.order
    assert (base is not None)==z["adopted"]
    assert encode(asdict(link) if link else None)==z["first_link"]

    def count(a,ev):
        physical(ev,z["worlds"][str(ev["case"])])
        n=len(ev["trace"])
        totals[a]["steps"]+=n
        totals[a]["executions"]+=1
        totals[a][ev["role"]]+=1
        return n

    for e in sources:
        if e["kind"]=="run":
            count("enrol",e)
    def compare_counts():
        for a in totals:
            assert all(totals[a][k]==n for k,n in z["totals"][a].items())

    if base is None:
        assert not z["history"] and not z["held"] and not z["final"]
        compare_counts()
        return dict(seed=seed,entered=False,metrics=totals)
    live={a:base for a in arms}
    links={a:{base:link} for a in arms}
    memories={a:{p:deepcopy(m) for p,m in cache.items()} for a in arms}
    held,proof,between={},{},[]
    for a in arms:
        proof[a]=[]
    experienced={}

    def hold(i):
        held[i]={}
        for region,group in z["held"][str(i)].items():
            held[i][region]={}
            for a,v in group.items():
                assert len(v)==c["held_each"]
                held[i][region][a]=[(s["case"],s["result"]) for s in v]
                for s in v:
                    assert s["role"]=="held" and on_first(s,live[a]) is None
                    count(a,s)
            assert len({tuple(x for x,_ in v) for v in held[i][region].values()})==1

    hold(0)
    for i,stage in enumerate(z["history"]):
        assert stage["region"]==c["regions"][i]
        offset=(10+i)*1000
        roots=tuple(range(offset,offset+c["discovery_ordinary"]+c["batches"]*c["ordinary_per_batch"]))
        panel=tuple(range(offset+100,offset+100+c["panel"]))
        compare=[]
        for a,h in stage["arms"].items():
            old=live[a]
            recorded=h["generic"]["events"]+h["review"]+h["complete"]
            arena=Recorded(recorded)
            data,candidate=follow(arena,roots,panel,old,links[a],memories[a],a,seed,i,c)
            assert not arena.order and encode(data)==h
            live[a]=candidate
            q=totals[a]
            q["retained_review_blocks"]+=h["lineage"] is not None
            q["produced_narrower_hypothesis"]+=h["learned_boundary"] is not None
            questions,run,spent,groups={},{},{},{}
            ordinary,local=[],[]
            for e in recorded:
                k=e["kind"]
                if k in ("prefix_bank","review_prefix"):
                    for v in e["prefixes"] if k=="prefix_bank" else e["sites"]:
                        assert v["case"] not in spent
                        spent[v["case"]]=v["paid"]
                        q["learning_steps"]+=v["paid"]
                if k=="review_question":
                    id=e["case"]
                    assert id not in questions
                    questions[id]=e
                    if e["role"]=="prospective":
                        assert ("ordinary_review",id) not in run and e["ordinary_result"] is None
                    else:
                        assert run["ordinary_review",id]["result"]==e["ordinary_result"]!=3
                    continue
                if k=="review_answer":
                    f=e["data"]
                    id=f["case"]
                    t=f["live"]["t"]
                    left=run["ordinary_review",id]
                    right=run["review_parent",id]
                    assert e["role"]==questions[id]["role"] and questions[id]["before"]==f["live"]
                    assert left["trace"][:t]==right["trace"][:t]
                    assert left["trace"][t]["at"]==f["live"] and right["trace"][t]["at"]==f["parent"]
                    assert f["live"]["x"]==f["parent"]["x"] and f["live"]["action"]!=f["parent"]["action"]
                    assert (left["result"],right["result"])==(f["live_result"],f["parent_result"])
                    category=label(left["result"],right["result"])
                    q["response_"+str(category)]+=1
                    q["asked_"+e["role"]]+=1
                    q["ordinary_failure_retest_parent_better"]+=(e["role"]=="failed" and category==0)
                    q["ordinary_failure_retest_parent_worse"]+=(e["role"]=="failed" and category==1)
                    local.append((id,category))
                if k!="run":
                    continue
                r,id=e["role"],e["case"]
                assert (r,id) not in run
                run[r,id]=e
                n=count(a,e)
                if r in ("ordinary","ordinary_review"):
                    ordinary.append(id)
                    n-=spent.get(id,0)
                    q["learning_steps"]+=n
                    q["ongoing_ordinary"]+=1
                    for limit in c["step_landmarks"]:
                        if q["learning_steps"]<=limit:
                            q[f"ordinary_{limit}"]+=1
                            q[f"both_{limit}"]+=e["result"]==3
                    if a in experienced:
                        before,version,role=experienced[a]
                        t=on_first(e,before)
                        q["continued_changes_after_"+role]+=t is not None
                        if t is not None:
                            proof[a].append(dict(kind="continuation",from_block=version,role=role,
                                                 block=i,case=id,time=t,result=e["result"]))
                else:
                    q["learning_steps"]+=n
                if r.startswith("whole_"):
                    groups.setdefault(r.removeprefix("whole_"),[]).append(e)
            assert tuple(ordinary)==roots and len(questions)==len(local)
            assert len(local)<=c["review_banks"]*(c["prospective_per_bank"]+c["failed_per_bank"])
            assert sum(role in ("diagnostic","rehearsal","review_parent") for role,_ in run) <= (
                c["diagnostic_limit"]+c["batches"]*c["practice_per_batch"])
            profiles={role:[e["result"] for e in arr] for role,arr in groups.items()}
            assert all(tuple(e["case"] for e in arr)==panel for arr in groups.values())
            assert profiles==h["choice"]["profiles"]
            ref=profiles["current"]
            t=h["choice"]["role"]
            assert t=="current" or strict(profiles[t],ref)
            assert t!="current" or not any(strict(v,ref) for v in profiles.values())
            q["selected_"+t]+=1
            if "narrowed" in profiles:
                q["recheck_narrowed_seen_actions"]+=sum(
                    any(x["at"]["action"]!=y["at"]["action"] for x,y in zip(a0["trace"],b0["trace"]))
                    for a0,b0 in zip(groups["current"],groups["narrowed"]))
                q["narrow_unchanged_final"]+=profiles["narrowed"]==ref
                q["narrow_final_gain_sites"]+=sum(strict([b],[a0]) for a0,b in zip(ref,profiles["narrowed"]))
                q["narrow_final_lost_sites"]+=sum(bool(a0&~b) for a0,b in zip(ref,profiles["narrowed"]))
                q["narrow_admissible"]+=strict(profiles["narrowed"],ref)
            if t!="current":
                experienced[a]=(old,i,t)
                proof[a].append(dict(kind="decision",block=i,role=t,profile=profiles,
                                     selected_host=h["lineage"],narrow=h["learned_boundary"],observed=local))
            compare.append(dict(choice=t,profile=profiles,questions=local,
                                gate=h["learned_boundary"]["gate"] if h["learned_boundary"] else None,
                                deployed=encode(asdict(candidate))))
        x,y=compare
        between.append(dict(block=i,same_actions=(
                            [e["trace"] for e in stage["arms"][arms[0]]["generic"]["events"] if e.get("role")=="ordinary"]
                            +[e["trace"] for e in stage["arms"][arms[0]]["review"] if e.get("role")=="ordinary_review"] ==
                            [e["trace"] for e in stage["arms"][arms[1]]["generic"]["events"] if e.get("role")=="ordinary"]
                            +[e["trace"] for e in stage["arms"][arms[1]]["review"] if e.get("role")=="ordinary_review"]),
                            same_questions=x["questions"]==y["questions"],same_guess=x["gate"]==y["gate"],
                            same_whole_profiles=x["profile"]==y["profile"],same_deployed=x["deployed"]==y["deployed"]))
        if i+1 in c["held_rounds"]:
            hold(i+1)
    compare_counts()
    for a,p in live.items():
        assert encode(asdict(p))==z["final"][a]
        assert totals[a]["ongoing_ordinary"]==len(c["regions"])*(c["discovery_ordinary"]+c["batches"]*c["ordinary_per_batch"])
        assert totals[a]["learning_steps"]==sum(
            len(e["trace"]) for stage in z["history"] for e in (
                   stage["arms"][a]["generic"]["events"]+stage["arms"][a]["review"]+stage["arms"][a]["complete"])
            if e["kind"]=="run")
    return dict(seed=seed,entered=True,metrics=totals,held=held,cases=proof,comparison=between)


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    assert end["code"]==0 and end["parameter_updates"]==0
    assert all(digest(REPO/path)==h for path,h in start["inputs"].items())
    c=start["contract"]
    checked=[]
    totals={a:Counter() for a in ("enrol",*c["arms"])}
    assert {p.name for p in (HERE/"run1/data").glob("*.json.gz")}=={f"{s}.json.gz" for s in c["candidate_seeds"]}
    for s in c["candidate_seeds"]:
        with gzip.open(HERE/"run1/data"/f"{s}.json.gz","rt",encoding="utf8") as f:
            case=json.load(f)
        assert case["seed"]==s
        result=inspect(case,c)
        checked.append(result)
        for a,n in result["metrics"].items():
            totals[a].update(n)
    assert [r["seed"] for r in checked if r["entered"]]==end["enrolled"]
    assert all(totals[a][k]==n for a,q in end["totals"].items() for k,n in q.items())
    write(out/"summary.json",dict(native=end,totals=totals,seeds=checked))
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    main()
