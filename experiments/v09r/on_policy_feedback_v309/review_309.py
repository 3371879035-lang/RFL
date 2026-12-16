"""Audit exact physical pairings and the evidence actually used for applicability."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from run_309 import (C,OLD308,OUT,REPO,V308,HERE,ACTIONS,Credit,Contrast,choose,digest,
                     normalize,offers,read,select,view,write)
from audit_296 import physical,relation


def pulse(step):
    return [step["made"],step["heat"]-step["at"]["x"][1],int(step["damaged"]),int(step["missed"])]


def edits(row,programs):
    for e in row["edits"]:
        at=row["trace"][e["tick"]]["at"]
        assert e["action"]==at["action"]
        if e.get("kind")!="follow":
            continue
        t=e["tick"]
        x=e["state"][:len(at["x"])]
        assert x==at["x"]
        former=t-e["state"][-3]
        assert 0<=former<t and pulse(row["trace"][former])+pulse(row["trace"][t-1])==e["response"]
        revision=e.get("revisions",())
        for k,p in enumerate(revision):
            r=programs[p["token"]].read(view(e),p["proposal"],e["goal"])
            assert normalize(r)==p["receipt"] and r[0]==p["action"]
            if k:
                assert revision[k-1]["action"]==p["proposal"]
        if revision:
            assert revision[-1]["action"]==e["action"]


def compare_held(r,programs,stats,witnesses,w,s):
    owner=r["own"]
    for a,q in r.items():
        stats["both_"+a]+=q["result"]==3
    stats["held"]+=1
    for name in ("proposal","ordinary","inherited","installed"):
        other=r[name]
        ans=relation(owner["result"],other["result"])
        stats["own_vs_"+name+"_"+ans]+=1
        if owner["trace"]!=other["trace"]:
            stats["own_vs_"+name+"_different_trace"]+=1
            if name in ("proposal","ordinary"):
                t=next(i for i,(p,q) in enumerate(zip(owner["trace"],other["trace"])) if p!=q)
                witnesses.setdefault("held_"+name+"_"+ans,dict(seed=s,wave=w,case=owner["case"],tick=t,
                    own=owner["result"],other=other["result"],frame=owner["trace"][t]["at"]["x"],
                    actions=[owner["trace"][t]["at"]["action"],other["trace"][t]["at"]["action"]],
                    own_read=next((e for e in owner["edits"] if e["tick"]==t),None),
                    other_read=next((e for e in other["edits"] if e["tick"]==t),None)))
    for name in ("own","ordinary"):
        for e in r[name]["edits"]:
            for p in e.get("revisions",()):
                if p["token"]!=programs[name]:
                    continue
                stats["changed_"+name]+=1
                stats["revert_"+name]+=p["action"]==e["prior"]
                stats["distinct_action_"+name]+=p["action"]!=e["prior"]


def check(params):
    i,s=params
    z=read(OUT/"data"/f"{s}.json.gz")
    former=read(V308/"run1/data"/f"{OLD308['seed_start']+i}.json.gz")
    assert (z["seed"],z["index"],z["source_seed"])==(s,i,former["seed"])
    current=former["final"]
    proposal=f"{former['seed']}:{len(OLD308['worlds'])-1}:feedback"
    mem=([],[])
    programs={}
    phases={}
    witnesses={}
    counts=Counter()
    for e in z["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            assert e["current"]==current and e["proposal"]==proposal and e["world"]==C["worlds"][w]
            phases[w]=stats=Counter()
            refs,ordinary,trials={},{},defaultdict(list)
            pool=None
            panels,held=defaultdict(list),defaultdict(dict)
        elif k=="run":
            r=e["case"];role=e["role"]
            physical(e,z["worlds"][str(r)])
            edits(e,programs)
            counts.update({"episodes":1,"steps":len(e["trace"]),role:1})
            stats["held_steps" if role.startswith("held_") else
                  "verify_steps" if role.startswith("panel_") else "practice_steps"]+=len(e["trace"])
            if role=="ordinary":
                ordinary[r]=e
                if current==proposal:
                    refs[r]=e
                stats["ordinary_revised"]+=any(p["token"]==current for v in e["edits"] for p in v.get("revisions",()))
            elif role=="proposal_practice":
                refs[r]=e
                y,b=e["result"],ordinary[r]["result"]
                stats["proposal_vs_current_ordinary_"+relation(y,b)]+=1
            elif role.startswith("trial_"):
                trials[role[6:]].append(e)
            elif role.startswith("panel_"):
                panels[role[6:]].append(e)
            elif role.startswith("held_"):
                held[r][role[5:]]=e
                if len(held[r])==5:
                    compare_held(held[r],tokens,stats,witnesses,w,s)
        elif k=="question":
            if pool is None:
                assert set(refs)==set(ordinary)
                pool={r:f for r,b in refs.items() if (f:=offers(b,ordinary[r]))}
            q=choose(pool,[Credit(v,C["neighbors"]) for v in mem])
            assert normalize(q)==e["question"]
            pool.pop(q["root"])
            stats["questions"]+=1
        elif k=="answer":
            r,t,b,g=(q[k] for k in ("root","tick","proposal","goal"))
            base=refs[r]
            assert e["root"]==r and set(trials)=={"own","ordinary"}
            sets={"own":{b:base},"ordinary":{}}
            result={}
            for j,mode in enumerate(("own","ordinary")):
                for row in trials.pop(mode):
                    assert row["case"]==r and row["trace"][:t]==base["trace"][:t]
                    a=row["trace"][t]["at"]["action"]
                    assert a not in sets[mode]
                    cut=next(v for v in row["edits"] if v.get("kind")=="probe")
                    assert cut==dict(kind="probe",tick=t,proposal=b,action=a,own=(mode=="own"))
                    if mode=="ordinary":
                        assert all(v["tick"]<=t for v in row["edits"])
                    sets[mode][a]=row
                assert set(sets[mode])==set(ACTIONS)
                y=[sets[mode][a]["result"] for a in ACTIONS]
                assert y==e["acting"][mode]
                result[mode]=rows=[Contrast(r,g,b,a,q["view"],y[b],y[a]) for a in ACTIONS if a!=b]
                assert normalize(tuple(map(asdict,rows)))==e["contrasts"][mode]
                mem[j].extend(rows)
            for x,y in zip(result["own"],result["ordinary"]):
                assert x.tried==y.tried
                stats["effect_pairs"]+=1
                stats["transport_diff"]+=x.effect!=y.effect
                stats["transport_reverse"]+=x.effect*y.effect==-1
                stats["own_can_gain"]+=x.effect==1
                stats["ordinary_can_gain"]+=y.effect==1
                stats["different_later_trace"]+=sets["own"][x.tried]["trace"][t+1:]!=sets["ordinary"][x.tried]["trace"][t+1:]
                if x.effect*y.effect==-1:
                    label=f"reversal_{x.effect}"
                    witnesses.setdefault(label,dict(seed=s,wave=w,question=q,action=x.tried,
                        own=[x.reference,x.outcome],ordinary=[y.reference,y.outcome],
                        self_follow_actions=[u["at"]["action"] for u in sets["own"][x.tried]["trace"][t+1:]],
                        ordinary_follow_actions=[u["at"]["action"] for u in sets["ordinary"][x.tried]["trace"][t+1:]]))
        elif k=="drafts":
            tokens=e["tokens"]
            assert tokens["current"]==current and tokens["proposal"]==proposal
            for mode,rows in zip(("own","ordinary"),mem):
                c=Credit(rows,C["neighbors"])
                assert c.describe()==e["models"][mode]
                programs[tokens[mode]]=c
                stats["supported_"+mode]+=c.radius>=0
                stats["calibrated_root_actions_"+mode]+=c.validated_changes
            expected=min(C["questions"],sum(bool(offers(b,ordinary[r])) for r,b in refs.items()))
            assert stats["questions"]==expected
        elif k=="adopt":
            verdict=e["decision"]
            means={k:tuple(z["result"] for z in v) for k,v in panels.items()}
            costs={k:sum(len(z["trace"]) for z in v) for k,v in panels.items()}
            assert normalize(select(means,costs,verdict["priority"]))==verdict
            pick=verdict["role"]
            current=tokens[pick]
            assert current==e["chosen"]
            stats["retain_"+pick]+=1
            if pick in ("ordinary","own"):
                proposal=current
                mem=([],[])
                witnesses["retain_"+pick]=dict(seed=s,wave=w,decision=verdict,token=current,
                    panel=[dict(case=r["case"],end=r["result"],edits=r["edits"]) for r in panels[pick]
                           if any(q["token"]==current for e2 in r["edits"] for q in e2.get("revisions",()))])
    assert counts==z["counts"] and current==z["final"]
    return dict(seed=s,counts=counts,phases=phases,witnesses=witnesses)


def main():
    output=HERE/"analysis1"
    output.mkdir()
    m=json.loads((OUT/"start.json").read_bytes())
    e=json.loads((OUT/"exit.json").read_bytes())
    assert e["code"]==e["parameter_updates"]==0 and all(digest(REPO/k)==h for k,h in m["inputs"].items())
    phases=defaultdict(Counter)
    total=Counter()
    output_rows=[]
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for x in pool.map(check,m["seeds"]):
            for k,v in x["phases"].items():
                phases[k].update(v)
            total.update(x["counts"])
            output_rows.append(x)
    assert total==e["totals"]
    write(output/"summary.json",dict(lives=len(output_rows),inputs=len(m["inputs"]),totals=total,phases=phases))
    write(output/"per_life.json",output_rows)


if __name__=="__main__":
    main()
