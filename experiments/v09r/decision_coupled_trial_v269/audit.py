"""Stored feedback and behavior audit, not another run of the environment."""
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from math import exp, isclose, log
from pathlib import Path
import gzip
import hashlib
import json

from questions import Memory, V268, View, clone, code, key, legal_labels, without_answer
from applicability import suggest
from revision import Policy, V264, V265, allowed, category, dlt, learn_receipts, offered, plan, strategy

HERE = Path(__file__).resolve().parent
C = json.loads((HERE/"contract.json").read_bytes())
ARMS = C["arms"]
ADAPTIVE = ARMS[:-1]
H = C["horizon"]
S = spec_from_file_location("public_readout_v269", V264/"audit.py")
R = module_from_spec(S)
S.loader.exec_module(R)


def load(p):
    return json.loads(p.read_bytes())


def loadz(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return json.load(f)


def canon(a):
    return json.loads(json.dumps(a,allow_nan=False))


def close(a,b):
    return isclose(a,b,abs_tol=1e-12,rel_tol=1e-11)


def score_pair(z, ref, candidate):
    y = category(dlt(ref["req"],candidate["req"]))
    z.update(tasks=1, successes=int(all(candidate["req"])),
             effect_fix=int(y==2), effect_harm=int(y==0),
             different_path=int(candidate["suffix"]!=ref["suffix"]))


def calc_forecast(mem, q, x):
    u,v=q
    a,b=[1,1,1],[1,1,1]
    for e in mem.events.values():
        actual={plan(j["strategy"]):j["run"]["req"] for j in e["grid"]}
        if u not in actual or v not in actual:
            continue
        y=category(dlt(actual[u],actual[v]))
        b[y]+=1
        if plan(e["current"])==u:
            a[y]+=1
    n,m=sum(a),sum(b)
    d=[k/n for k in a];r=[k/m for k in b]
    dist=(21,21,21,10,8,8,21,21,8,10)
    s=sum((1+exp(-sum(abs(z-w)/j for z,w,j in zip(x,point,dist))/(10*.35)))*lr/2
          for point,lr in mem.examined.get(q,()))
    w=1/(1+exp(-s))
    p=[(1-w)*j+w*k for j,k in zip(d,r)]
    js=sum((1-w)*j*log(j/g)+w*k*log(k/g) for j,k,g in zip(d,r,p))
    return dict(direct=d,relations=r,mixture=p,w=w,js=max(0.,js),extra=m-n,previous_direction=n-3)


def actions(q, actor, views):
    outputs=[]
    for x in views:
        a=actor.at(x)
        outputs.append(q[1] if q and a==q[0] and allowed(q[2],x) else a)
    return outputs


def spectrum(rows, actor, views):
    if not views:
        return 0.
    mixed={}
    for _,p,q in rows:
        sig=tuple(actions(q,actor,views))
        mixed[sig]=mixed.get(sig,0.)+p
    # Explicit ordered branch pairs, independent of the runtime concentration formula.
    return sum(p*q*sum(i!=j for i,j in zip(a,b))
               for a,p in mixed.items() for b,q in mixed.items())/len(views)


def read_life(z, all_stats, ongoing, holding, omissions, examples):
    old=loadz(V265/"run2/data"/f'{z["source"]}.json.gz')
    style=next(m for m in C["source_order"] if old["kept"][m])
    assert old["eligible"] and style==z["style"]
    assert z["original_rule"]==old["methods"][style]["proposal"]
    assert all(z[k]==old[k] for k in ("macro","scope"))
    origin=Policy(old["actor_id"][style+"_kept"],z["macro"])
    assert canon(origin.state())==z["initial"]
    actors={m:origin for m in ARMS}
    memory={m:Memory() for m in ADAPTIVE}
    history={m:[] for m in ADAPTIVE}
    revision_origin={}
    totals=Counter(lives=1)
    locals_={m:defaultdict(Counter) for m in ARMS}
    changes={m:[] for m in ADAPTIVE}

    def physical(r,a,who,chosen):
        full=r["prefix"]+a["suffix"]
        R.physical(full,H)
        assert a["actor"]==who and a["steps"]==len(a["suffix"])
        assert a["req"]==[not full[-1][-2],any(x[3] for x in full)]
        if r["point"] is None:
            assert chosen is None and a["chosen"] is None and not a["suffix"] and r["complete"]
        else:
            assert plan(a["chosen"])==chosen
        expect={}
        for t in a["triggers"]:
            if t["explicit"]:
                assert t["t"]==0 and tuple(t["word"])==chosen[0]
            else:
                assert chosen[1] and t["t"]>=20 and t["word"]==z["macro"]
            expect.update({t["t"]+j:x for j,x in enumerate(t["word"]) if t["t"]+j<a["steps"]})
        assert expect=={p:k for p,k,b in a["slots"]}
        for p,k,b in a["slots"]:
            assert a["suffix"][p][0]==(b%8+k%8)%8+8*(k//8)

    def panel(name, layout, cap, played, applying):
        records={r["id"]:r for k in ("ordinary","searches") for r in cap[k]}
        assert len(records)==len(cap["ordinary"])+len(cap["searches"])
        assert [r["id"] for r in cap["ordinary"]]+[r["id"] for r in cap["searches"] if r["point"]] == [
            x["task"] for x in played]
        for r in records.values():
            u,v=r["prefix"],r["alternatives"]
            assert len(u)==r["at"] and r["steps"]==len(u)+len(v)-int(bool(v and r["point"]))
            assert r["map"] in (range(90109,90113) if layout=="shift" else range(90101,90109))
            if r["point"]:
                assert not r["complete"]
                s=r["point"];x=s["atoms"]
                assert R.values(s["public"])==x[10:] and x[130]==r["at"] and R.applies(z["original_rule"],x)
                if v:
                    assert v[-1]==u[-1]
            if r["complete"]:
                R.physical(u,H)
        for case in played:
            assert set(case["results"])==set(applying)
            r=records[case["task"]]
            for m,a in case["results"].items():
                p=applying[m]
                physical(r,a,p.id,p.at(r["point"]["atoms"]) if r["point"] else None)
        totals.update({name+"_tasks":len(played),name+"_runs":sum(len(r["results"]) for r in played),
                       name+"_prefix_steps":sum(r["steps"] for r in records.values()),
                       name+"_suffix_steps":sum(a["steps"] for r in played for a in r["results"].values())})
        return records

    for t,c in enumerate(z["life"]):
        layout="old" if t<C["switch_to_new"] else "shift" if t<C["return_to_old"] else "return"
        assert (c["cycle"],c["layout"])==(t,layout)
        assert canon({m:a.state() for m,a in actors.items()})==c["before"]
        raw=panel("deployment",layout,c["capture"],c["played"],actors)
        totals["cycles"]+=1
        pub=[(r["task"],raw[r["task"]]["point"]["atoms"]) for r in c["played"] if raw[r["task"]]["point"]]
        rows={r["task"]:r["results"] for r in c["played"]}
        for task,j in rows.items():
            for m,v in j.items():
                score_pair(ongoing[layout][m],j["kept_frozen"],v)
                score_pair(locals_[m]["deploy"],j["kept_frozen"],v)
            if actors["decision"].id in revision_origin:
                c0=revision_origin[actors["decision"].id]
                a=j["decision"]
                if a["suffix"]!=j["kept_frozen"]["suffix"]:
                    c0["later_uses"]+=1
                    c0["later_first_difference"] = c0.get("later_first_difference",
                        dict(cycle=t,task=task,behavior=a["chosen"],new=a["req"],original=j["kept_frozen"]["req"]))
        drafts={};omitted=None;omit=None
        for m in ADAPTIVE:
            a=actors[m];mem=memory[m];prior=history[m];now=[]
            saved=clone(mem) if m=="decision" else None
            ready=[(j,rows[j][m]) for j,_ in pub if not all(rows[j][m]["req"])]
            records=c["practice"][m]
            assert len(records)==min(len(ready),C["deployment"]["diagnoses_per_arm"])
            s=all_stats[m]
            for k,trial in enumerate(records):
                event=trial["event"];sel=trial["selection"];pred=sel["chosen"]
                assert [j for j,_ in ready]==sel["available"]
                offers=[]
                for j,done in ready:
                    x=raw[j]["point"];r=plan(done["chosen"]);w=offered(x["atoms"],x["public"]["go"],r,origin.origin,prior+now)
                    offer=(r,strategy(r[0],not r[1]),strategy(w,r[1]),strategy(w,not r[1]))
                    f=[calc_forecast(mem,(r,q),x["atoms"]) for q in offer[1:]]
                    offers.append((offer,f,max(p["js"] for p in f)))
                old_choice=max(range(len(ready)),key=lambda j:round(offers[j][2],12))
                assert sel["reader"]==ready[old_choice][0]
                view=View(mem,prior+now,t)
                idx=range(len(ready)) if m=="decision" else [old_choice if m=="reader" else 0]
                assert list(idx)==sel["indices"]
                calculations={}
                for j,v in zip(idx,sel["scores"],strict=True):
                    q,d=ready[j];o,fx,js=offers[j]
                    spec=dict(expect=[dict(p,**{"from":o[0],"to":a}) for p,a in zip(fx,o[1:],strict=True)])
                    pre=view.project(spec,raw[q],d["req"])
                    other=[x for key_,x in pub if key_!=q]
                    D=spectrum(pre,a,other)
                    assert close(v,D)
                    # Build ranks with stored computed D for exact decimal ties; independent formula agrees.
                    calculations[j]=(v,js,pre,other)
                chosen=max(idx,key=lambda j:(round(calculations[j][0],12),round(offers[j][2],12)))
                q,done=ready.pop(chosen);r=raw[q];offer,fs,js=offers[chosen]
                D,_,pre,other=calculations[chosen]
                assert q==event["id"]==pred["id"] and event["cycle"]==t and event["policy"]==a.id
                assert sel["other_views"]==len(other) and close(pred["information"],js)
                assert canon(offer)==pred["menu"] and offer[0]==plan(event["current"])
                assert event["atoms"]==r["point"]["atoms"] and event["go"]==r["point"]["public"]["go"]
                assert [(v[0],v[2]) for v in canon(pre)]==[(v[0],v[2]) for v in sel["preanswer"]]
                for (_,p,_),(_,p0,_) in zip(pre,sel["preanswer"],strict=True):
                    assert close(p,p0)
                grid=event["grid"]
                assert grid[0]["run"]==done and len(grid)==4 and len(set(offer))==4
                assert grid[0]["run"]["suffix"][:20]==grid[1]["run"]["suffix"][:20]
                assert grid[2]["run"]["suffix"][:20]==grid[3]["run"]["suffix"][:20]
                for h,(g,mv) in enumerate(zip(grid,offer,strict=True)):
                    assert g["cell"]==h and plan(g["strategy"])==mv
                    physical(r,g["run"],a.id+f"/answer{h}" if h else a.id,mv)
                for h,(f,g,p) in enumerate(zip(fs,pred["expect"],offer[1:],strict=True)):
                    assert key(g)==(offer[0],p)
                    for name,v in f.items():
                        if isinstance(v,list):
                            assert all(close(a1,b1) for a1,b1 in zip(v,g[name],strict=True))
                        else:
                            assert close(v,g[name])
                before,_=suggest(mem,prior+now,now,t,"calibrated")
                fb=mem.receive(event,pred["expect"])
                assert canon(fb)==trial["feedback"]
                now.extend(learn_receipts(event,"current",origin.origin,t))
                after,_=suggest(mem,prior+now,now,t,"calibrated")
                y=tuple(v["label"] for v in trial["feedback"])
                assert canon(code(after))==trial["witnessed_draft"]
                assert [code(after)]==[u for rs,_,u in pre if rs==y]
                assert all(v in legal_labels(done["req"]) for v in y)
                diff=sum(x!=v for x,v in zip(actions(code(before),a,other),actions(code(after),a,other)))
                switch=q!=sel["reader"]
                s.update(probes=1,not_first=int(chosen!=0),not_reader=int(switch),
                         positive_D=int(D>1e-12),D_sum=D,
                         changed_draft=int(code(before)!=code(after)),
                         changed_existing_draft=int(before is not None and after is not None and code(before)!=code(after)),
                         changed_other_action=int(bool(diff)),other_action_changes=diff,
                         actual_repair_packet=int(2 in y),actual_harm_packet=int(0 in y),
                         actual_sign_conflict=int(0 in y and 2 in y))
                if m=="decision":
                    if switch and omit is None:
                        omit=k
                    if switch and diff and len(examples["question"])<12:
                        examples["question"].append(dict(seed=z["seed"],cycle=t,task=q,reader=sel["reader"],
                            guessed_D=D,available=list(sel["available"]),scores=sel["scores"],
                            actual=list(y),actual_policy_before=before,actual_policy_after=after,
                            true_prior=done["req"],true_replies=[x["run"]["req"] for x in grid[1:]],
                            prior_program=canon(offer[0]),alternatives=canon(offer[1:]),changed_other_actions=diff))
            if m=="decision" and omit is not None:
                omitted=without_answer(saved,prior,[r["event"] for r in records],omit,origin.origin,t)
            history[m].extend(now)
            p,_=suggest(mem,history[m],now,t,"calibrated")
            assert canon(p)==c["proposals"][m]
            drafts[m]=p
            s.update(drafted=int(p is not None),adoptions=int(c["adopted"][m]))
            totals.update({m+"_packets":len(records),m+"_tests":3*len(records),
                m+"_test_steps":sum(o["run"]["steps"] for f in records for o in f["event"]["grid"][1:])})
        different=omit is not None and code(omitted)!=code(drafts["decision"])
        assert c["omission"]==dict(index=omit,proposal=canon(omitted),differs=different)
        omissions.update(cycles_with_switch=int(omit is not None),cycles_different_final_draft=int(different))
        val=c["validation"]
        variants={m:actors[m].rewrite(p) for m,p in drafts.items() if p is not None}
        shadow=actors["decision"].rewrite(omitted) if different and omitted is not None else None
        assert bool(val)==bool(variants or different)
        if val:
            actual={}
            for m,p in variants.items():
                actual[m+"/before"]=actors[m]
                actual[m+"/candidate"]=p
            if different:
                actual["decision/before"]=actors["decision"]
            if shadow:
                actual["decision/without"]=shadow
            assert val["candidates"]==canon({m:p.state() for m,p in variants.items()})
            assert val["shadow"]==canon(shadow.state() if shadow else None)
            rd=panel("adoption",layout,val["capture"],val["played"],actual)
            assert not set(rd)&set(raw)
            keep={}
            for m in ADAPTIVE:
                results=[q["results"] for q in val["played"]]
                differences=[x for a in results for x in dlt(a[m+"/before"]["req"],a[m+"/candidate"]["req"])] if m in variants else []
                keep[m]=1 in differences and -1 not in differences
                assert c["adopted"][m]==keep[m]
                if m in variants:
                    for ans in results:
                        score_pair(locals_[m]["adoption"],ans[m+"/before"],ans[m+"/candidate"])
                if keep[m]:
                    changes[m].append(t)
            if different:
                before="decision/before";full="decision/candidate" if "decision" in variants else before
                absent="decision/without" if shadow else before
                full_trial=[];without_trial=[];effect=[]
                for rr in val["played"]:
                    e=rr["results"]
                    f,w,b=e[full],e[absent],e[before]
                    score_pair(omissions,w,f)
                    full_trial+=dlt(b["req"],f["req"]);without_trial+=dlt(b["req"],w["req"])
                    if f["suffix"]!=w["suffix"]:
                        effect.append(dict(task=rr["task"],before=b["req"],with_reply=f["req"],without_reply=w["req"],
                                           plans=[f["chosen"],w["chosen"]]))
                full_keep=1 in full_trial and -1 not in full_trial
                absent_keep=1 in without_trial and -1 not in without_trial
                totals.update(shadow_runs=len(val["played"]) if shadow else 0,
                              shadow_steps_included=sum(x["results"][absent]["steps"] for x in val["played"]) if shadow else 0)
                omissions.update(panels_with_action_difference=int(bool(effect)),
                                 only_with_answer_keeps=int(full_keep and not absent_keep),
                                 only_without_answer_keeps=int(absent_keep and not full_keep),
                                 both_keep=int(full_keep and absent_keep))
                ex=dict(seed=z["seed"],cycle=t,quest=c["practice"]["decision"][omit]["event"]["id"],
                        with_answer=drafts["decision"],without_answer=omitted,
                        with_keep=full_keep,without_keep=absent_keep,actual=effect,later_uses=0)
                examples["whole"].append(ex)
                if full_keep and effect:
                    revision_origin[variants["decision"].id]=ex
            else:
                totals.update(shadow_runs=0,shadow_steps_included=0)
            for m,pass_ in keep.items():
                if pass_:
                    actors[m]=variants[m]
        else:
            assert not any(c["adopted"].values())
        assert canon({m:p.state() for m,p in actors.items()})==c["after"]
    assert canon({m:p.state() for m,p in actors.items()})==z["final"]
    for m,ts in changes.items():
        all_stats[m].update(lives_changed=int(bool(ts)),lives_changed_again=int(len(ts)>=2))
    for t,kept in z["held"].items():
        panel("held",t,kept["capture"],kept["played"],actors)
        ord_={r["id"] for r in kept["capture"]["ordinary"]}
        for r in kept["played"]:
            typ=t+("_ordinary" if r["task"] in ord_ else "_focal")
            es=r["results"]
            for m,v in es.items():
                score_pair(holding[typ][m],es["kept_frozen"],v)
                score_pair(locals_[m]["held_"+typ],es["kept_frozen"],v)
    return totals,dict(seed=z["seed"],source=z["source"],per_arm=locals_)


def main():
    p=HERE/"run1";n=load(p/"native.json");index=load(p/"start.json")
    assert n["exit"]==n["optimizer_steps"]==0 and n["inputs"]==len(index["pins"])
    for f,v in index["pins"].items():
        with Path(f).open("rb") as h:
            assert hashlib.file_digest(h,"sha256").hexdigest()==v
    stats=defaultdict(Counter)
    held=defaultdict(lambda:defaultdict(Counter))
    deployment=defaultdict(lambda:defaultdict(Counter))
    omissions=Counter()
    examples={"question":[],"whole":[]}
    exact=Counter();world=[]
    started=0
    for i,m,k in index["queue"]:
        seed=C["seed_start"]+10*i+k
        z=loadz(p/"data"/f"{seed}.json.gz")
        assert (z["seed"],z["source"],z["style"],z["replicate"])==(seed,C["source_low"]+i,m,k)
        counts,w=read_life(z,stats,deployment,held,omissions,examples)
        world.append(w);exact.update(counts)
        started+=1
        if started%4==0:
            print(started,"stored lives checked",flush=True)
    assert set(exact)==set(n["counts"]) and exact==n["counts"]
    assert sum(x for k,x in exact.items() if k.endswith("_steps"))==n["steps"]
    o=HERE/"analysis1"
    o.mkdir()
    for k,v in (("summary",dict(native=n,selection=stats,held=held,ongoing=deployment,omission=omissions)),
                ("cases",examples),("per_life",world)):
        with (o/(k+".json")).open("x",encoding="utf8") as f:
            json.dump(v,f,indent=2,allow_nan=False)
    print(json.dumps(dict(selection=stats,omission=omissions,held=held,ongoing=deployment),indent=2))


if __name__=="__main__":
    main()
