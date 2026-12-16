"""Check from traces that whole outcomes inform later guesses, not their own trials."""
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import gzip
import hashlib
import json

from trial_memory import V269, WholePractice, TrialView, capture_pairs, code, fit, key, choose
from applicability import Memory
from revision import Policy, V265, allowed, category, dlt, learn_receipts, offered, plan, strategy

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"contract.json").read_bytes())
A=C["arms"];LEARN=A[:-1];P="practice_learning";H=C["horizon"]
spec=spec_from_file_location("read_whole_from_raw_v269",V269/"audit.py")
U=module_from_spec(spec);spec.loader.exec_module(U)
R=U.R


def read(p):
    return json.loads(p.read_bytes())


def saved(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return json.load(f)


def paired(output, before, after):
    U.score_pair(output,before,after)


def life(z,learned,shadows,held,ongoing,examples):
    parent=saved(V265/"run2/data"/f'{z["source"]}.json.gz')
    r=next(k for k in C["source_order"] if parent["kept"][k])
    assert r==z["style"] and parent["eligible"] and z["original_rule"]==parent["methods"][r]["proposal"]
    assert all(z[k]==parent[k] for k in ("macro","scope"))
    base=Policy(parent["actor_id"][r+"_kept"],z["macro"])
    assert U.canon(base.state())==z["initial"]
    actors={k:base for k in A}
    memories={k:Memory() for k in LEARN}
    history={k:[] for k in LEARN}
    books={k:WholePractice() for k in LEARN}
    counts=Counter(lives=1)
    used={}
    life_stats={k:Counter() for k in A}

    def actual(frame,a,actor,selected):
        path=frame["prefix"]+a["suffix"];R.physical(path,H)
        assert a["actor"]==actor and a["steps"]==len(a["suffix"])
        assert a["req"]==[not path[-1][-2],any(g[3] for g in path)]
        if frame["point"] is not None:
            assert plan(a["chosen"])==selected
        else:
            assert selected is None and a["chosen"] is None and not a["suffix"] and frame["complete"]
        commands={}
        for t in a["triggers"]:
            if t["explicit"]:
                assert t["t"]==0 and tuple(t["word"])==selected[0]
            else:
                assert selected[1] and t["t"]>=20 and t["word"]==z["macro"]
            commands.update({t["t"]+i:k for i,k in enumerate(t["word"]) if t["t"]+i<a["steps"]})
        assert commands=={i:k for i,k,b in a["slots"]}
        assert all(a["suffix"][i][0]==(b%8+k%8)%8+8*(k//8) for i,k,b in a["slots"])

    def panel(where,region,capture,played,policies):
        raw={s["id"]:s for p in ("ordinary","searches") for s in capture[p]}
        order=[s["id"] for s in capture["ordinary"]]+[s["id"] for s in capture["searches"] if s["point"]]
        assert len(raw)==len(capture["ordinary"])+len(capture["searches"])
        assert order==[q["task"] for q in played]
        for q in raw.values():
            pr,extra=q["prefix"],q["alternatives"]
            assert q["at"]==len(pr) and q["steps"]==len(pr)+len(extra)-int(bool(extra and q["point"]))
            assert q["map"] in (range(90109,90113) if region=="shift" else range(90101,90109))
            if q["point"]:
                p=q["point"]
                assert R.values(p["public"])==p["atoms"][10:] and p["atoms"][130]==q["at"]
                assert R.applies(z["original_rule"],p["atoms"])
                if extra:assert extra[-1]==pr[-1]
            if q["complete"]:R.physical(pr,H)
        for k in played:
            row=raw[k["task"]]
            assert set(k["results"])==set(policies)
            for j,a in k["results"].items():
                p=policies[j]
                actual(row,a,p.id,p.at(row["point"]["atoms"]) if row["point"] else None)
        counts.update({where+"_tasks":len(played),where+"_runs":sum(len(q["results"]) for q in played),
                       where+"_prefix_steps":sum(r["steps"] for r in raw.values()),
                       where+"_suffix_steps":sum(a["steps"] for q in played for a in q["results"].values())})
        return raw

    for t,c in enumerate(z["life"]):
        region="old" if t<C["switch_to_new"] else "shift" if t<C["return_to_old"] else "return"
        assert (c["cycle"],c["layout"])==(t,region)
        assert U.canon({m:a.state() for m,a in actors.items()})==c["before"]
        counts["cycles"]+=1
        raw=panel("deployment",region,c["capture"],c["played"],actors)
        rows={x["task"]:x["results"] for x in c["played"]}
        public=[(k,raw[k]["point"]["atoms"]) for k in rows if raw[k]["point"] is not None]
        for k,row in rows.items():
            for m,r in row.items():
                paired(ongoing[region][m],row["kept_frozen"],r)
                paired(life_stats[m],row["kept_frozen"],r)
            live=actors[P].id
            if live in used and raw[k]["point"] is not None:
                ex,without=used[live];a=raw[k]["point"]["atoms"]
                actual_chosen=plan(row[P]["chosen"])
                if actual_chosen!=without.at(a):
                    ex["later_uses"]+=1
                    if "later_example" not in ex:
                        ex["later_example"]=dict(cycle=t,task=k,actual_program=actual_chosen,
                                                  other_program_readout=without.at(a),factual=row[P]["req"])
        proposals={};no_read=None;covered={}
        for m in LEARN:
            b=books[m];use=b if m==P else None;mm=memories[m];a=actors[m];hist=history[m];fresh=[]
            src=c["practice"][m]
            ready=[(raw[k],rows[k][m]) for k,_ in public if not all(rows[k][m]["req"])]
            assert len(src)==min(len(ready),C["deployment"]["diagnoses_per_arm"])
            for v in src:
                sel=v["select"];event=v["event"]
                assert [q["id"] for q,_ in ready]==sel["available"]
                view=TrialView(mm,hist+fresh,t,use)
                rankings=[];expect=[]
                for (q,p),num in zip(ready,sel["scores"],strict=True):
                    x=q["point"]["atoms"];s=plan(p["chosen"]);word=offered(x,q["point"]["public"]["go"],s,base.origin,hist+fresh)
                    menu=(s,strategy(s[0],not s[1]),strategy(word,s[1]),strategy(word,not s[1]))
                    forecast=[dict(U.calc_forecast(mm,(s,k),x),**{"from":s,"to":k}) for k in menu[1:]]
                    branches=view.project(dict(expect=forecast),q,p["req"])
                    projection=U.spectrum(branches,a,[x for k,x in public if k!=q["id"]])
                    assert U.close(projection,num)
                    info=max(g["js"] for g in forecast)
                    rankings.append((round(num,12),round(info,12)))
                    expect.append((menu,forecast,branches,info))
                j=max(range(len(ready)),key=lambda i:rankings[i])
                if use is not None and b.ids:
                    plain=choose(ready,a,base.origin,hist+fresh,mm,t,public,None)
                    learned[m]["different_questions_same_data"]+=int(plain["chosen"]["id"]!=sel["chosen"]["id"])
                q,done=ready.pop(j);menu,forecast,branches,info=expect[j];take=sel["chosen"]
                assert q["id"]==take["id"]==event["id"] and event["cycle"]==t and event["policy"]==a.id
                assert U.close(info,take["information"]) and U.canon(menu)==take["menu"]
                assert event["atoms"]==q["point"]["atoms"] and event["go"]==q["point"]["public"]["go"]
                assert len(event["grid"])==4 and len(set(menu))==4 and event["grid"][0]["run"]==done
                assert menu[0]==plan(event["current"])
                for i,(act,e) in enumerate(zip(menu,event["grid"],strict=True)):
                    assert act==plan(e["strategy"]) and e["cell"]==i
                    actual(q,e["run"],a.id+f"/answer{i}" if i else a.id,act)
                for e,g in zip(forecast,take["expect"],strict=True):
                    assert key(e)==key(g)
                    for k in ("direct","relations","mixture"):
                        assert all(U.close(x,y) for x,y in zip(e[k],g[k],strict=True))
                    assert all(U.close(e[k],g[k]) for k in ("w","extra","previous_direction","js"))
                for (y,p,rec),(r,s,h) in zip(U.canon(branches),sel["preanswer"],strict=True):
                    assert y==r and rec==h and U.close(p,s)
                f=mm.receive(event,take["expect"])
                assert U.canon(f)==v["feedback"]
                lab=tuple(x["label"] for x in f)
                fresh.extend(learn_receipts(event,"current",base.origin,t))
                draft,_=fit(mm,hist,fresh,t,use)
                assert code(draft)==next(p for y,_,p in branches if y==lab)
                assert U.canon(code(draft))==v["after_draft"]
            q,e=fit(mm,hist,fresh,t,use);proposals[m]=q
            assert c["proposed"][m]==U.canon(q) and c["retrieved_whole"][m]==U.canon(e)
            st=learned[m]
            st.update(queries=len(src),drafts=int(q is not None),read_cycles=int(bool(e)),
                      held_drafts=int(c["kept"][m]),read_examples=len(e),reverse_read=sum(x["reverse"] for x in e))
            for x in e:
                assert x["id"] in b.ids and x["cycle"]<t
                st.update({"read_y"+str(x["y"]):1,"read_rejected":int(not x["kept"])})
            if q is not None:
                candidate=key(q)
                witness=set(q["witness"] or ())
                st["new_scope_uses_whole_witness"]+=int(any(x["id"] in witness for x in e))
                old_bad=[r for r in b.earlier(candidate,t) if r["y"]==0
                         and a.at(r["atoms"])==candidate[0] and allowed(q["test"],r["atoms"])]
                covered[m]=bool(old_bad)
                st["drafts_cover_old_harm"]+=int(bool(old_bad))
            if m==P:no_read,_=fit(mm,hist,fresh,t,None)
            hist.extend(fresh)
            counts.update({m+"_packets":len(src),m+"_tests":len(src)*3,
                           m+"_test_steps":sum(a["run"]["steps"] for r in src for a in r["event"]["grid"][1:])})
        different=code(no_read)!=code(proposals[P]);assert c["different"]==different
        assert U.canon(no_read)==c["without_whole"]
        shadows.update(different_draft=int(different),only_read_drafted=int(different and no_read is None),
                       only_blind_drafted=int(different and proposals[P] is None))
        drafts={m:actors[m].rewrite(r) for m,r in proposals.items() if r is not None}
        v=c["validation"]
        assert bool(v)==bool(different or drafts)
        actual_pairs={m:[] for m in LEARN}
        kept={m:False for m in LEARN}
        if v:
            variants={}
            for m,q in drafts.items():
                variants[m+"/before"]=actors[m];variants[m+"/candidate"]=q
            blind=actors[P].rewrite(no_read) if different and no_read else None
            if different:variants[P+"/before"]=actors[P]
            if blind:variants[P+"/shadow"]=blind
            assert U.canon({m:q.state() for m,q in drafts.items()})==v["drafts"]
            assert U.canon(blind.state() if blind else None)==v["shadow"]
            rv=panel("adoption",region,v["capture"],v["played"],variants)
            assert not set(rv)&set(raw)
            for m in drafts:
                obs=[(q["results"][m+"/before"],q["results"][m+"/candidate"]) for q in v["played"]]
                ds=[v for a,b in obs for v in dlt(a["req"],b["req"])]
                kept[m]=1 in ds and -1 not in ds
                actual_pairs[m]=capture_pairs(t,m,rv,v["played"],kept[m])
                st=learned[m]
                st.update(draft_new_harm=int(-1 in ds),old_and_new_harm=int(covered[m] and -1 in ds))
                for q in actual_pairs[m]:
                    assert q["from"]!=q["to"] and q["task"] in rv
                    st["whole_y"+str(category(dlt(q["before"],q["after"])))]+=1
                    st["whole_from_kept" if kept[m] else "whole_from_rejected"]+=1
            shadow_rows=[]
            if different:
                ref_id=P+"/shadow" if blind is not None else P+"/before"
                active_id=P+"/candidate" if P in drafts else P+"/before"
                diffs=[];current_gains=[]
                for w in v["played"]:
                    rr=w["results"];a,b=rr[ref_id],rr[active_id];f=rr[P+"/before"]
                    if blind is not None:shadow_rows.append(a)
                    paired(shadows,a,b)
                    current_gains+=dlt(f["req"],a["req"])
                    if a["suffix"]!=b["suffix"]:
                        diffs.append(dict(task=w["task"],current=f["req"],read=b["req"],blind=a["req"],
                                          chosen=[b["chosen"],a["chosen"]]))
                passes=1 in current_gains and -1 not in current_gains
                shadows.update(panels_actually_different=int(bool(diffs)),
                               only_read_keeps=int(kept[P] and not passes),only_blind_keeps=int(passes and not kept[P]),
                               both_keep=int(kept[P] and passes))
                ex=dict(seed=z["seed"],cycle=t,read=proposals[P],blind=no_read,read_kept=kept[P],blind_kept=passes,
                        retrieved=c["retrieved_whole"][P],cases=diffs,later_uses=0)
                examples.append(ex)
                if kept[P] and diffs:
                    used[drafts[P].id]=(ex,blind or actors[P])
            counts.update(shadow_runs=len(shadow_rows),shadow_steps_included=sum(r["steps"] for r in shadow_rows))
        assert kept==c["kept"] and U.canon(actual_pairs)==c["recorded_whole"]
        for m in LEARN:
            counts[m+"_whole_pairs"]+=len(actual_pairs[m])
            books[m].record(t,actual_pairs[m])
            if kept[m]:actors[m]=drafts[m]
        assert U.canon({m:a.state() for m,a in actors.items()})==c["after"]
    for k,b in z["held"].items():
        panel("held",k,b["capture"],b["played"],actors)
        ordinary={r["id"] for r in b["capture"]["ordinary"]}
        for e in b["played"]:
            q=e["results"];tag=k+("_ordinary" if e["task"] in ordinary else "_focal")
            for m,a in q.items():
                paired(held[tag][m],q["kept_frozen"],a)
            paired(held[tag]["learning_vs_gate"],q["gate_only"],q[P])
    assert U.canon({m:a.state() for m,a in actors.items()})==z["final"]
    return counts,dict(seed=z["seed"],source=z["source"],deployment=life_stats)


def main():
    p=HERE/"run1";n=read(p/"native.json");idx=read(p/"start.json")
    assert n["exit"]==n["optimizer_steps"]==0 and len(idx["pins"])==n["inputs"]
    for f,h in idx["pins"].items():
        with Path(f).open("rb") as x:assert hashlib.file_digest(x,"sha256").hexdigest()==h
    summary={m:Counter() for m in LEARN}
    shadow=Counter();held=defaultdict(lambda:defaultdict(Counter))
    ongoing=defaultdict(lambda:defaultdict(Counter))
    all_counts=Counter();worlds=[];examples=[]
    for j,(i,m,k) in enumerate(idx["queue"],1):
        seed=C["seed_start"]+10*i+k
        z=saved(p/"data"/f"{seed}.json.gz")
        assert (z["seed"],z["source"],z["style"],z["replicate"])==(seed,C["source_low"]+i,m,k)
        a,b=life(z,summary,shadow,held,ongoing,examples)
        all_counts.update(a);worlds.append(b)
        if j%4==0:
            print(j,"stored lives checked",flush=True)
    assert set(all_counts)==set(n["counts"]) and dict(all_counts)==n["counts"]
    assert sum(v for k,v in all_counts.items() if k.endswith("_steps"))==n["steps"]
    o=HERE/"analysis1";o.mkdir()
    v=dict(native=n,mechanism=summary,same_data=shadow,held=held,ongoing=ongoing)
    for k,d in (("summary",v),("examples",examples),("per_life",worlds)):
        with (o/(k+".json")).open("x",encoding="utf8") as f:json.dump(d,f,indent=2,allow_nan=False)
    print(json.dumps(v,indent=2))


if __name__=="__main__":
    main()
