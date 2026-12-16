"""Read back held policies, physical receipts and genuine whole-choice divergence."""
from collections import Counter
from dataclasses import asdict
from random import Random
import gzip
import json

from run_288 import HERE,REPO,Policy,Ledger,learn,write,digest
from audit_286 import Recorded,physical,encode,on_first,label
from rfl_whole_choice import ROLES


def strict(new,old):
    pairs=tuple(zip(new,old,strict=True))
    return any(a!=b for a,b in pairs) and not any(b&~a for a,b in pairs)


def choices(panel_entries,priority,practice):
    v={r:tuple(e["result"] for e in rows) for r,rows in panel_entries.items()}
    cost={r:sum(len(e["trace"]) for e in rows) for r,rows in panel_entries.items()}
    qualified=[r for r,values in v.items() if r!="current" and strict(values,v["current"])]
    front=[r for r in qualified if not any(strict(v[s],v[r]) for s in qualified)]
    if not practice:
        chosen="proposed" if "proposed" in qualified else "current"
    elif not front:
        chosen="current"
    else:
        best={}
        for r in front:
            old=best.get(v[r])
            if old is None or (cost[r],ROLES.index(r))<(cost[old],ROLES.index(old)):
                best[v[r]]=r
        chosen=next(x for x in priority if x in best.values())
    return dict(role=chosen,admissible=qualified,frontier=front,profiles=v,panel_steps=cost,priority=priority)


def inspect(z,c):
    arms=c["arms"]
    seed=z["seed"]
    active={a:Policy() for a in arms}
    memories={a:{} for a in arms}
    totals={a:Counter() for a in arms}
    final_banks={}
    branches=[]
    next_life=[]
    just_after_fork=None

    def count(a,rec):
        physical(rec,z["worlds"][str(rec["case"])])
        n=len(rec["trace"])
        totals[a][rec["role"]]+=1
        totals[a]["steps"]+=n
        totals[a]["executions"]+=1
        return n

    def hold(i):
        stage={}
        for zone,bank in z["held"][str(i)].items():
            stage[zone]={}
            ids=set()
            for a,rows in bank.items():
                assert len(rows)==c["held_each"]
                ids.add(tuple(r["case"] for r in rows))
                for r in rows:
                    assert r["role"]=="held" and on_first(r,active[a]) is None
                    count(a,r)
                stage[zone][a]=[(r["case"],r["result"]) for r in rows]
            assert len(ids)==1
        final_banks[i]=stage

    hold(0)
    n=c["discovery_ordinary"]+c["ordinary_per_batch"]*c["batches"]
    for i,row in enumerate(z["history"]):
        assert row["region"]==c["regions"][i]
        roots=tuple(range(i*1000,i*1000+n))
        panel=tuple(range(i*1000+100,i*1000+100+c["panel"]))
        shared=[]; future={}
        starts_equal=active[arms[0]]==active[arms[1]]
        for a,h in row["arms"].items():
            current=active[a]
            if current not in memories[a]:
                memories[a][current]=Ledger(True)
            feedback=h["feedback"]
            recorded=Recorded(feedback["events"])
            out,next_policy=learn(recorded,roots,panel,current,memories[a][current],a,seed,i,c)
            assert not recorded.order and encode(out)==h
            active[a]=next_policy
            q=totals[a]
            prefix={}
            panes={}
            ordinary={}
            for e in feedback["events"]:
                if e["kind"]=="prefix_bank":
                    for p in e["prefixes"]:
                        assert p["case"] not in prefix
                        prefix[p["case"]]=p["paid"]
                        q["learning_steps"]+=p["paid"]
                if e["kind"]=="run":
                    steps=count(a,e)
                    r,id=e["role"],e["case"]
                    if r=="ordinary":
                        steps-=prefix.get(id,0)
                    q["learning_steps"]+=steps
                    if r=="ordinary":
                        ordinary[id]=e
                        for limit in c["step_landmarks"]:
                            if q["learning_steps"]<=limit:
                                q[f"ordinary_{limit}"]+=1
                                q[f"both_{limit}"]+=e["result"]==3
                    elif r.startswith("whole_"):
                        panes.setdefault(r.removeprefix("whole_"),[]).append(e)
            future[a]=ordinary
            assert tuple(ordinary)==roots
            assert all(tuple(x["case"] for x in v)==panel for v in panes.values())
            priority=list(ROLES)
            Random(seed*131071+i).shuffle(priority)
            options=choices(panes,priority,a=="practice_choice")
            assert encode(options)==h["choice"]
            r=options["role"]
            q["selected_"+r]+=1
            q["third_only_admissible"]+=options["admissible"]==["ungated"]
            q["third_strictly_better_both_admissible"]+=(
                len(options["admissible"])==2 and strict(options["profiles"]["ungated"],options["profiles"]["proposed"]))
            q["equal_profiles_both_admissible"]+=(
                len(options["admissible"])==2 and options["profiles"]["ungated"]==options["profiles"]["proposed"])
            shared.append((a,feedback,options))
        if just_after_fork is not None:
            left,right=(future[a] for a in arms)
            by_result=Counter()
            changes=[]
            for key in roots:
                a,b=left[key],right[key]
                by_result[label(a["result"],b["result"])]+=1
                delta=next((j for j,(u,v) in enumerate(zip(a["trace"],b["trace"]))
                            if u["at"]["action"]!=v["at"]["action"]),None)
                if delta is not None:
                    assert a["trace"][:delta]==b["trace"][:delta]
                    assert a["trace"][delta]["at"]["x"]==b["trace"][delta]["at"]["x"]
                    changes.append(dict(case=key,time=delta,ref=a["trace"][delta]["at"]["action"],
                                        retained=b["trace"][delta]["at"]["action"],
                                        ref_result=a["result"],retained_result=b["result"]))
            next_life.append(dict(after=just_after_fork,counts=by_result,changes=changes))
            just_after_fork=None
        if starts_equal and shared[0][1]==shared[1][1] and shared[0][2]["role"]!=shared[1][2]["role"]:
            left,right=shared[0][2],shared[1][2]
            branches.append(dict(block=i,from_role=left["role"],selected=right["role"],
                                 evidence=right,report=shared[1][1]["panel"]))
            just_after_fork=i
        if i+1 in c["held_rounds"]:
            hold(i+1)
    for a in arms:
        assert all(totals[a][k]==n for k,n in z["totals"][a].items())
        assert encode(asdict(active[a]))==z["final"][a]
        assert totals[a]["learning_steps"]==sum(len(e["trace"]) for s in z["history"]
                   for e in s["arms"][a]["feedback"]["events"] if e["kind"]=="run")
    return dict(seed=seed,arms=totals,controlled_branches=branches,continuations=next_life,held=final_banks)


def main():
    dest=HERE/"analysis1"
    dest.mkdir()
    r=HERE/"run1"
    start=json.loads((r/"start.json").read_bytes())
    end=json.loads((r/"exit.json").read_bytes())
    assert end["code"]==0 and end["parameter_updates"]==0
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    c=start["contract"]
    assert {p.name for p in (r/"data").glob("*.json.gz")}=={f"{s}.json.gz" for s in c["seeds"]}
    reports=[]
    totals={a:Counter() for a in c["arms"]}
    for seed in c["seeds"]:
        with gzip.open(r/"data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        assert z["seed"]==seed
        v=inspect(z,c)
        reports.append(v)
        for a,q in v["arms"].items():
            totals[a].update(q)
    assert all(totals[a][k]==n for a,q in end["totals"].items() for k,n in q.items())
    write(dest/"summary.json",dict(totals=totals,lives=reports,native=end))
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    main()
