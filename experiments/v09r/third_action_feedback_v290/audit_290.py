"""Recover actual triple timing, outcome comparisons and the resulting next actions."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import gzip
import json

from run_290 import HERE,REPO,digest,enrol,follow,write
from audit_289 import LogArena,strict
from audit_286 import Recorded,physical,encode,on_first,label


def inspect(z,c):
    seed=z["seed"]
    arms=c["arms"]
    totals={a:Counter() for a in ("enrol",*arms)}
    beginning=[e for x in z["enrol"] for e in x["record"]["feedback"]["events"]]
    loaded=LogArena(beginning,z["worlds"])
    pre,active,link,cache=enrol(loaded,seed,c)
    assert encode(pre)==z["enrol"] and not loaded.order
    assert (active is not None)==z["adopted"]
    assert encode(asdict(link) if link else None)==z["first_link"]

    def measure(a,r):
        physical(r,z["worlds"][str(r["case"])])
        n=len(r["trace"])
        totals[a]["steps"]+=n
        totals[a]["executions"]+=1
        totals[a][r["role"]]+=1
        return n

    def counts():
        assert all(totals[a][k]==v for a,n in z["totals"].items() for k,v in n.items())

    for e in beginning:
        if e["kind"]=="run":
            measure("enrol",e)
    if active is None:
        assert not z["history"] and not z["held"] and not z["final"]
        counts()
        return dict(seed=seed,entered=False,totals=totals)

    live={a:active for a in arms}
    links={a:{active:link} for a in arms}
    memory={a:{p:deepcopy(m) for p,m in cache.items()} for a in arms}
    later={}
    held={}
    witnesses=[]
    matched=[]

    def hold(i):
        out={}
        for name,zone in z["held"][str(i)].items():
            out[name]={}
            for a,rows in zone.items():
                for r in rows:
                    assert r["role"]=="held" and on_first(r,live[a]) is None
                    measure(a,r)
                out[name][a]=[(e["case"],e["result"]) for e in rows]
            assert all(len(v)==c["held_each"] for v in out[name].values())
            assert len({tuple(i for i,_ in x) for x in out[name].values()})==1
        held[i]=out

    hold(0)
    for i,block in enumerate(z["history"]):
        assert block["region"]==c["regions"][i]
        offset=(10+i)*1000
        roots=tuple(range(offset,offset+c["discovery_ordinary"]+c["batches"]*c["ordinary_per_batch"]))
        checked={a:{} for a in arms}
        panels=tuple(range(offset+100,offset+100+c["panel"]))
        for a,raw in block["arms"].items():
            before=live[a]
            entries=raw["generic"]["events"]+raw["review"]+raw["extra"]+raw["complete"]
            vault=Recorded(entries)
            h,actor=follow(vault,roots,panels,before,links[a],memory[a],a,seed,i,c)
            assert not vault.order and encode(h)==raw
            live[a]=actor
            q=totals[a]
            rants,asked,spent,facts,parents={},{},{},{},{}
            ordinary=[]
            traced={}
            receipts={}
            for e in entries:
                k=e["kind"]
                if k in ("prefix_bank","review_prefix"):
                    for s in e["prefixes"] if k=="prefix_bank" else e["sites"]:
                        assert s["case"] not in spent
                        spent[s["case"]]=s["paid"]
                        q["learning_steps"]+=s["paid"]
                elif k in ("review_answer","extra_parent_answer"):
                    f=e["data"]
                    n=f["case"]
                    assert n not in facts
                    t=f["live"]["t"]
                    first=rants["ordinary_review",n]
                    old=parents[n]
                    assert first["trace"][:t]==old["trace"][:t]
                    assert f["live"]==first["trace"][t]["at"]
                    assert f["parent"]==old["trace"][t]["at"] and f["parent"]["x"]==f["live"]["x"]
                    assert f["parent"]["action"]!=f["live"]["action"]
                    assert (f["live_result"],f["parent_result"])==(first["result"],old["result"])
                    facts[n]=f
                    q["old_pairs"]+=1
                elif k=="third_question":
                    n=e["case"]
                    assert n not in asked
                    f=facts[n]
                    assert e["live"]==f["live_result"]!=3 and e["parent"]==f["parent_result"]!=3
                    assert e["selected"] not in (f["live"]["action"],f["parent"]["action"])
                    assert 0<=e["selected"]<4
                    asked[n]=e
                elif k=="third_answer":
                    trip=e["data"]
                    f=trip["pair"]
                    n=f["case"]
                    assert f==facts[n]
                    new=rants["third_replay",n]
                    old=rants["ordinary_review",n]
                    t=f["live"]["t"]
                    assert new["trace"][:t]==parents[n]["trace"][:t]==old["trace"][:t]
                    where=new["trace"][t]["at"]
                    assert trip["third"]==where
                    assert where["x"]==f["live"]["x"] and where["action"]==asked[n]["selected"]
                    y=new["result"]
                    assert y==trip["result"]
                    good=strict([y],[f["live_result"]]) and strict([y],[f["parent_result"]])
                    assert good==e["improves_both"]
                    q["beats_both"]+=good
                    q["fully_completed_by_third"]+=y==3
                    q["third_loses_a_goal_of_an_original"]+=bool((f["live_result"]|f["parent_result"])&~y)
                    traced[n]=e
                    r=new["trace"][t]
                    checked[a][n]=dict(failure=f,selected=where["action"],result=y,
                                      local=[r["made"],where["x"][1]-r["heat"]],
                                      prediction=asked[n]["prediction"])
                    if good:
                        witnesses.append(dict(kind="third_improves",block=i,arm=a,case=n,
                                               original=f["live_result"],parent=f["parent_result"],
                                               result=y,steps=len(new["trace"])))
                if k!="run":
                    continue
                role,n=e["role"],e["case"]
                assert (role,n) not in rants
                rants[role,n]=e
                steps=measure(a,e)
                if role in ("review_parent","extra_parent"):
                    parents[n]=e
                if role in ("ordinary","ordinary_review"):
                    steps-=spent.get(n,0)
                    ordinary.append(n)
                    q["learning_steps"]+=steps
                    for target in c["step_landmarks"]:
                        if q["learning_steps"]<=target:
                            q[f"ordinary_{target}"]+=1
                            q[f"both_{target}"]+=e["result"]==3
                    if a in later:
                        i0,ref=later[a]
                        t=on_first(e,ref)
                        if t is not None:
                            q["actual_continuation_uses_third"]+=1
                            witnesses.append(dict(kind="continuation",arm=a,since=i0,block=i,
                                                   case=n,moment=t,result=e["result"]))
                else:
                    q["learning_steps"]+=steps
                if role.startswith("whole_"):
                    receipts.setdefault(role.removeprefix("whole_"),[]).append(e)

            assert tuple(ordinary)==roots
            assert len(traced)==len(asked)
            assert sum(r in ("third_replay","extra_parent") for r,_ in rants)<=c["extra_trials"]
            assert sum(r in ("diagnostic","rehearsal","review_parent","third_replay","extra_parent") for r,_ in rants)<=19
            assert all(tuple(e["case"] for e in arr)==panels for arr in receipts.values())
            profiles={k:[e["result"] for e in v] for k,v in receipts.items()}
            assert profiles==raw["choice"]["profiles"]
            role=raw["choice"]["role"]
            v0=profiles["current"]
            assert role=="current" or strict(profiles[role],v0)
            assert role!="current" or not any(strict(p,v0) for p in profiles.values())
            q["selected_"+role]+=1
            if raw["third_support"] is not None:
                assert "third" in profiles
                supports=raw["third_support"]["support"]
                assert all(traced[n]["improves_both"] for n in supports)
                q["third_drafts"]+=1
                v=profiles["third"]
                q["third_eligible"]+=strict(v,v0)
                q["third_gain_in_whole"]+=sum(strict([p],[x]) for x,p in zip(v0,v))
                q["third_losses_in_whole"]+=sum(bool(x&~p) for x,p in zip(v0,v))
                q["whole_third_changed_actions"]+=sum(any(s["at"]["action"]!=t["at"]["action"]
                    for s,t in zip(x["trace"],y["trace"])) for x,y in zip(receipts["current"],receipts["third"]))
                witnesses.append(dict(kind="whole_trial",block=i,arm=a,kept=role=="third",
                                      evidence=raw["third_support"],profiles=profiles))
            else:
                assert "third" not in profiles
            if role=="third":
                later[a]=(i,before)
            elif role!="current":
                later.pop(a,None)
        A,B="third_random","third_from_feedback"
        if (block["arms"][A]["actors"]["current"]==block["arms"][B]["actors"]["current"]
                and block["arms"][A]["lineage"]==block["arms"][B]["lineage"]):
            for n,x in checked[A].items():
                y=checked[B].get(n)
                if y is not None and x["failure"]==y["failure"]:
                    matched.append(dict(block=i,case=n,random=x,feedback=y))
        if i+1 in c["held_rounds"]:
            hold(i+1)
    counts()
    for a,p in live.items():
        assert encode(asdict(p))==z["final"][a]
        q=totals[a]
        assert q["ordinary"]+q["ordinary_review"]==len(c["regions"])*len(roots)
        assert q["learning_steps"]==sum(len(e["trace"]) for stage in z["history"] for e in (
              stage["arms"][a]["generic"]["events"]+stage["arms"][a]["review"]
              +stage["arms"][a]["extra"]+stage["arms"][a]["complete"]) if e["kind"]=="run")
    return dict(seed=seed,entered=True,totals=totals,held=held,examples=witnesses,controlled_third_matches=matched)


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    assert end["code"]==0 and end["parameter_updates"]==0
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    c=start["contract"]
    directory=HERE/"run1/data"
    assert {p.name for p in directory.glob("*.json.gz")}=={f"{k}.json.gz" for k in c["candidate_seeds"]}
    examined=[]
    sums={a:Counter() for a in ("enrol",*c["arms"])}
    for k in c["candidate_seeds"]:
        with gzip.open(directory/f"{k}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        assert z["seed"]==k
        evidence=inspect(z,c)
        examined.append(evidence)
        for a,p in evidence["totals"].items():
            sums[a].update(p)
    assert [v["seed"] for v in examined if v["entered"]]==end["enrolled"]
    assert all(sums[a][k]==n for a,s in end["totals"].items() for k,n in s.items())
    write(out/"summary.json",dict(total=sums,seeds=examined,native=end))
    print(json.dumps(sums,indent=2))


if __name__=="__main__":
    main()
