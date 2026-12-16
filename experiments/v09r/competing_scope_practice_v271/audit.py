"""Independently trace proposal competition, measured effects, and later learning."""
from collections import Counter, defaultdict
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import gzip
import hashlib
import json

from competition import V270, WholePractice, capture_pairs, capture_pilot, choose, code, fit
from applicability import Memory
from revision import Policy,V265,category,dlt,learn_receipts,plan

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"contract.json").read_bytes());A=C["arms"];L=A[:-1];H=C["horizon"]
s=spec_from_file_location("read_actual_paths_v270",V270/"audit.py")
U=module_from_spec(s);s.loader.exec_module(U)
R=U.R
canon=U.U.canon
pair=U.paired


def load(p):
    return json.loads(p.read_bytes())


def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return json.load(f)


def review(z,role,physical_compare,held,deployed,examples):
    src=read(V265/"run2/data"/f'{z["source"]}.json.gz')
    tag=next(r for r in C["source_order"] if src["kept"][r])
    assert src["eligible"] and tag==z["style"] and z["original_rule"]==src["methods"][tag]["proposal"]
    assert all(z[k]==src[k] for k in ("scope","macro"))
    origin=Policy(src["actor_id"][tag+"_kept"],z["macro"]);assert canon(origin.state())==z["initial"]
    actor={m:origin for m in A};mem={m:Memory() for m in L};hist={m:[] for m in L};book={m:WholePractice() for m in L}
    acts={m:{} for m in L};adopt_count=Counter()
    counts=Counter(lives=1);id_seen=set()

    def actual(raw,r,who,q):
        path=raw["prefix"]+r["suffix"]
        R.physical(path,H)
        assert r["actor"]==who and r["steps"]==len(r["suffix"])
        assert r["req"]==[not path[-1][-2],any(v[3] for v in path)]
        assert (plan(r["chosen"]) if r["chosen"] is not None else None)==q
        if q is None:
            assert raw["complete"] and not raw["point"] and not r["suffix"]
        else:
            assert raw["point"] and not raw["complete"]
        cmd={}
        for s in r["triggers"]:
            if s["explicit"]:
                assert s["t"]==0 and tuple(s["word"])==q[0]
            else:
                assert q[1] and s["t"]>=20 and s["word"]==z["macro"]
            cmd.update({s["t"]+i:b for i,b in enumerate(s["word"]) if s["t"]+i<r["steps"]})
        assert cmd=={i:j for i,j,_ in r["slots"]}
        assert all(r["suffix"][i][0]==(b%8+j%8)%8+8*(j//8) for i,j,b in r["slots"])

    def capture(name,c,region):
        rows=[r for m in ("ordinary","searches") for r in c[m]]
        keys={r["id"] for r in rows}
        assert len(rows)==len(keys) and not (id_seen & keys)
        id_seen.update(keys)
        for r in rows:
            p=r["prefix"];x=r["point"];b=r["alternatives"]
            assert r["at"]==len(p) and r["steps"]==len(p)+len(b)-int(bool(x and b))
            assert r["map"] in (range(90109,90113) if region=="shift" else range(90101,90109))
            if x:
                assert not r["complete"] and R.values(x["public"])==x["atoms"][10:]
                assert x["atoms"][130]==r["at"] and R.applies(z["original_rule"],x["atoms"])
                if b:assert b[-1]==p[-1]
            if r["complete"]:R.physical(p,H)
        counts[name+"_prefix_steps"]+=sum(r["steps"] for r in rows)
        return {r["id"]:r for r in rows}

    def panel(name,c,region,played,p):
        raw=capture(name,c,region)
        assert [t["task"] for t in played]==[r["id"] for r in c["ordinary"]]+[r["id"] for r in c["searches"] if r["point"]]
        for e in played:
            r=raw[e["task"]];x=r["point"]
            assert set(e["results"])==set(p)
            for m,a in e["results"].items():
                q=p[m]
                actual(r,a,q.id,q.at(x["atoms"]) if x else None)
        counts.update({name+"_tasks":len(played),name+"_runs":sum(len(e["results"]) for e in played),
                       name+"_suffix_steps":sum(a["steps"] for e in played for a in e["results"].values())})
        return raw

    for t,x in enumerate(z["life"]):
        region="old" if t<C["switch_to_new"] else "shift" if t<C["return_to_old"] else "return"
        assert (x["cycle"],x["layout"])==(t,region) and canon({m:p.state() for m,p in actor.items()})==x["before"]
        counts["cycles"]+=1
        raw=panel("deployment",x["capture"],region,x["played"],actor)
        result={j["task"]:j["results"] for j in x["played"]}
        public=[(i,raw[i]["point"]["atoms"]) for i in result if raw[i]["point"]]
        for k,r in result.items():
            for m,z1 in r.items():
                pair(deployed[region][m],r["kept_frozen"],z1)
                if m in L and actor[m].id in acts[m] and raw[k]["point"]:
                    e,shadow=acts[m][actor[m].id]
                    p=shadow.at(raw[k]["point"]["atoms"])
                    if p!=plan(z1["chosen"]):
                        e["later_uses"]+=1
                        if "later" not in e:
                            e["later"]=dict(cycle=t,task=k,actual=z1["chosen"],readout_unplayed=p,req=z1["req"])

        primary={};rival={}
        for m in L:
            ready=[(raw[i],result[i][m]) for i,p in public if not all(result[i][m]["req"])]
            d=x["diagnosis"][m];fresh=[];stats=role[m]
            assert len(d)==min(len(ready),C["deployment"]["diagnoses_per_arm"])
            for e in d:
                a=choose(ready,actor[m],origin.origin,hist[m]+fresh,mem[m],t,public,book[m])
                assert canon(a)==e["select"]
                j=next(k for k,(r,_) in enumerate(ready) if r["id"]==a["chosen"]["id"])
                v,c=ready.pop(j);f=e["event"];programs=a["chosen"]["menu"]
                assert f["id"]==v["id"] and f["cycle"]==t and f["policy"]==actor[m].id
                assert f["atoms"]==v["point"]["atoms"] and f["go"]==v["point"]["public"]["go"]
                assert f["grid"][0]["run"]==c and plan(f["current"])==programs[0]
                for k,(p,row) in enumerate(zip(programs,f["grid"],strict=True)):
                    assert row["cell"]==k and plan(row["strategy"])==p
                    actual(v,row["run"],actor[m].id+f"/answer{k}" if k else actor[m].id,p)
                answer=mem[m].receive(f,a["chosen"]["expect"])
                assert canon(answer)==e["feedback"]
                fresh.extend(learn_receipts(f,"current",origin.origin,t))
                proposal,_=fit(mem[m],hist[m],fresh,t,book[m])
                assert canon(code(proposal))==e["after_draft"]
                y=tuple(v["label"] for v in answer)
                assert code(proposal)==next(p for r,_,p in a["preanswer"] if r==y)
            p,rows=fit(mem[m],hist[m],fresh,t,book[m])
            q,_=fit(mem[m],hist[m],fresh,t,None)
            q=q if m!="single" and q is not None and code(p)!=code(q) else None
            primary[m],rival[m]=p,q
            assert canon(p)==x["primary"][m] and canon(q)==x["rival"][m] and canon(rows)==x["retrieval"][m]
            hist[m].extend(fresh)
            w=set((p or {}).get("witness") or ())
            stats.update(packets=len(d),primary_drafts=int(p is not None),rival_drafts=int(q is not None),
                         prior_pilot_records_read=sum(r["id"].startswith("trial/") for r in rows),
                         prior_pilot_in_witness=int(any(r["id"].startswith("trial/") and r["id"] in w for r in rows)))
            counts.update({m+"_packets":len(d),m+"_tests":3*len(d),
                m+"_diagnostic_steps":sum(q["run"]["steps"] for e in d for q in e["event"]["grid"][1:])})

        preliminary={m:[] for m in L};nomination={m:"primary" for m in L}
        assert bool(x["pilot"])==bool(any(primary.values()) or any(rival.values()))
        v=x["pilot"]
        if v:
            pr=capture("pilot",v["capture"],region)
            for m in L:
                a=actor[m];h=a.rewrite(primary[m]) if primary[m] else a
                q=a.rewrite(rival[m]) if rival[m] else h
                ps={"current":a,"primary":h,"rival":q}
                expected=[]
                for e in v["capture"]["searches"]:
                    if not e["point"]:continue
                    obs=e["point"]["atoms"];u,p,b=[ps[g].at(obs) for g in ("current","primary","rival")]
                    names=("primary","rival") if p!=b else ("current","primary") if p!=u else None
                    if names:
                        expected.append(dict(task=e["id"],roles=names,outputs=(p,b) if p!=b else (u,p),plan_set=(u,p,b)))
                order=[i for i in range(len(expected)) if expected[i]["roles"][1]=="rival"]+[
                       i for i in range(len(expected)) if expected[i]["roles"][1]!="rival"]
                k=C["pilot"]["comparisons_per_arm"]
                selected=order[:k] if m=="disagree" else list(range(min(len(expected),k)))
                report=v["jobs"][m];played=report["selected"]
                assert canon(expected)==report["options"] and len(played)==len(selected)
                difference=[]
                for i,rec in zip(selected,played,strict=True):
                    assert canon(expected[i])=={a:b for a,b in rec.items() if a!="runs"}
                    f=pr[rec["task"]]
                    for j,act,run in zip(rec["roles"],rec["outputs"],rec["runs"],strict=True):
                        actual(f,run,ps[j].id,plan(act))
                    if rec["roles"][1]=="rival":
                        difference.append(dlt(rec["runs"][0]["req"],rec["runs"][1]["req"]))
                prior=any(1 in d for d in difference);cost=any(-1 in d for d in difference)
                nomination[m]="rival" if prior and not cost else "primary"
                stats=role[m]
                stats.update(real_pilot_pairs=len(played),attempted_disputes=len(difference),rival_cases_tested=int(bool(difference)),
                             distinct_draft_effects=sum(d!=[0,0] for d in difference),uncompensated_rival_win=sum(1 in d and -1 not in d for d in difference),
                             primary_wins=sum(-1 in d and 1 not in d for d in difference),
                             mixed_tradeoffs=sum(-1 in d and 1 in d for d in difference),
                             choice_switched=int(nomination[m]=="rival"),
                             contexts_replaced_vs_earliest=int(set(selected)!=set(range(min(len(expected),k)))))
                preliminary[m]=capture_pilot(t,played,pr)
                counts[m+"_pilot_suffix_steps"]+=sum(q["steps"] for j in played for q in j["runs"])
        else:
            counts["pilot_prefix_steps"]+=0
            for m in L:counts[m+"_pilot_suffix_steps"]+=0
        assert x["nomination"]==nomination

        before={};blinds={}
        for m in L:
            q=(rival if nomination[m]=="rival" else primary)[m]
            if q is not None:
                before[m]=actor[m].rewrite(q)
                if nomination[m]=="rival" and primary[m] is not None:blinds[m]=actor[m].rewrite(primary[m])
        v=x["validation"];assert bool(v)==bool(before)
        final_pairs={m:[] for m in L};kept={m:False for m in L}
        if v:
            act={}
            for m,a in before.items():
                act[m+"/before"]=actor[m];act[m+"/candidate"]=a
                if m in blinds:act[m+"/original_nomination"]=blinds[m]
            assert v["challengers"]==canon({m:p.state() for m,p in before.items()})
            assert v["shadows"]==canon({m:p.state() for m,p in blinds.items()})
            rv=panel("validation",v["capture"],region,v["played"],act)
            extra=[]
            for m,a in before.items():
                trial=[q["results"] for q in v["played"]]
                ba,ca,sh=(m+k for k in ("/before","/candidate","/original_nomination"))
                difference=[d for e in trial for d in dlt(e[ba]["req"],e[ca]["req"])]
                kept[m]=1 in difference and -1 not in difference
                final_pairs[m]=capture_pairs(t,m,rv,v["played"],kept[m])
                role[m].update(verified_drafts=1,kept=int(kept[m]),trial_with_harm=int(-1 in difference))
                if nomination[m]=="rival":
                    key=sh if m in blinds else ba
                    score=physical_compare[m];effects=[];low=[]
                    for e in v["played"]:
                        q=e["results"];b,f=q[key],q[ca]
                        pair(score,b,f);low+=dlt(q[ba]["req"],b["req"])
                        if key==sh:extra.append(b)
                        if b["suffix"]!=f["suffix"]:
                            effects.append(dict(task=e["task"],primary=b["req"],rival=f["req"],current=q[ba]["req"],
                                                played=[b["chosen"],f["chosen"]]))
                    stay=1 in low and -1 not in low
                    score.update(same_field_panels=1,behavior_diff_panels=int(bool(effects)),rival_pass=int(kept[m]),
                                 primary_pass=int(stay),only_rival_pass=int(kept[m] and not stay),
                                 only_primary_pass=int(stay and not kept[m]))
                    e=dict(seed=z["seed"],cycle=t,method=m,primary=primary[m],rival=rival[m],primary_pass=stay,
                            rival_pass=kept[m],selected=v["capture"]["ordinary"][0]["id"] if v["capture"]["ordinary"] else None,
                            pilot=x["pilot"]["jobs"][m]["selected"],different=effects,later_uses=0)
                    examples.append(e)
                    if kept[m]:acts[m][a.id]=(e,blinds.get(m,actor[m]))
                if kept[m]:
                    actor[m]=a;adopt_count[m]+=1
            counts.update(shadow_runs=len(extra),shadow_steps_included=sum(q["steps"] for q in extra))
        assert canon(final_pairs)==x["whole_pairs"] and canon(preliminary)==x["pilot_pairs"] and x["kept"]==kept
        for m in L:
            book[m].record(t,preliminary[m]+final_pairs[m])
            counts.update({m+"_pilot_pairs":len(preliminary[m]),m+"_whole_pairs":len(final_pairs[m])})
        assert canon({m:a.state() for m,a in actor.items()})==x["after"]

    for m in L:role[m].update(lives_adapted=int(adopt_count[m]>0),lives_adapted_again=int(adopt_count[m]>=2))
    for side,z1 in z["held"].items():
        panel("held",z1["capture"],side,z1["played"],actor)
        norm={b["id"] for b in z1["capture"]["ordinary"]}
        for e in z1["played"]:
            tag=side+("_ordinary" if e["task"] in norm else "_focal");q=e["results"]
            for m,a in q.items():
                pair(held[tag][m],q["kept_frozen"],a)
            pair(held[tag]["disagree_vs_single"],q["single"],q["disagree"])
            pair(held[tag]["disagree_vs_ordered"],q["ordered"],q["disagree"])
    assert canon({m:a.state() for m,a in actor.items()})==z["final"]
    return counts


def main():
    p=HERE/"run1";n=load(p/"native.json");b=load(p/"start.json")
    assert n["exit"]==n["optimizer_steps"]==0 and n["inputs"]==len(b["pins"])
    for f,h in b["pins"].items():
        with Path(f).open("rb") as x:assert hashlib.file_digest(x,"sha256").hexdigest()==h
    roles={m:Counter() for m in L};shadows={m:Counter() for m in L}
    held=defaultdict(lambda:defaultdict(Counter));deployed=defaultdict(lambda:defaultdict(Counter))
    counts=Counter();cases=[]
    for j,(i,m,k) in enumerate(b["queue"],1):
        seed=C["seed_start"]+10*i+k;z=read(p/"data"/f"{seed}.json.gz")
        assert (z["seed"],z["source"],z["style"],z["replicate"])==(seed,C["source_low"]+i,m,k)
        counts.update(review(z,roles,shadows,held,deployed,cases))
        if j%4==0:print(j,"native lifetimes read",flush=True)
    assert set(counts)==set(n["counts"]) and dict(counts)==n["counts"]
    assert sum(v for k,v in counts.items() if k.endswith("_steps"))==n["steps"]
    o=HERE/"analysis1";o.mkdir()
    results=dict(native=n,roles=roles,same_panel=shadows,held=held,deployed=deployed)
    for k,v in (("summary",results),("cases",cases)):
        with (o/(k+".json")).open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)
    print(json.dumps(results,indent=2))


if __name__=="__main__":main()
