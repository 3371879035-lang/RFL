"""Only read stored executions: recompute actions, trace facts and compare equal-data models."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json

from run_300 import HERE,REPO,book_excluding,compile_source,digest,inputs,restore_fact,study,visit,write
from audit_296 import Tape,encode,physical,relation
from rfl_consequence_scope import Head,Reference
from rfl_scope_learning import Context,EditKey,Scope


def brier(p,actual):
    assert all(0<=v<=1 for v in p) and abs(sum(p)-1)<1e-12
    return sum((v-(i==actual))**2 for i,v in enumerate(p))


def audit(job):
    seed,i,orig,previous,hist,c=job
    with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
        z=json.load(f)
    assert (z["seed"],z["index"],z["previous_seed"])==(seed,i,previous["previous_seed"])
    tape=Tape(z)
    replica=study(tape,seed,i,orig,previous,c,hist)
    assert encode(replica)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.todo and all(not v for v in tape.by_case.values())
    _,b,_,origin=compile_source(orig,c["neighbors"])
    earlier=tuple(map(restore_fact,previous["earlier"]))
    seen,trial,asked,pay={}, {}, {}, defaultdict(list)
    common,slots=Counter(),{a:Counter() for a in ("common","directed")}
    arms={a:Counter() for a in c["arms"]}
    held,panel=defaultdict(dict),defaultdict(dict)
    changes=[]
    pairing=[]
    discovered=[]
    ex={}
    for e in z["events"]:
        kind=e["kind"]
        x,a=e.get("case"),e.get("arm","shared")
        if kind=="run":
            physical(e,z["worlds"][str(x)])
            r=e["role"]
            if r.startswith("held"):
                held[x][a,r]=e
            else:
                groups=arms.values() if a=="shared" else (
                    (arms[a],) if a in arms else (arms[g] for g in arms if g!="directed"))
                for g in groups:
                    g["learning_steps"]+=len(e["trace"])
                    if r.startswith("ordinary"):
                        for limit in c["step_landmarks"]:
                            g[f"ordinary_both_by_{limit}"]+=e["result"]==3 and g["learning_steps"]<=limit
            if r in ("ordinary_review","ordinary_reserve"):
                seen[x]=e
                common[r]+=1
            elif r=="past_draft_review":
                trial[a,x]=e
                common["replayed_old_draft"]+=1
            elif r=="paired_question":
                assert (a,x) in asked
                trial[a,x]=e
            elif r=="ordinary_after":
                arms[a]["ordinary_after_edits"]+=bool(tape.moves[id(e)])
                arms[a]["ordinary_after_both"]+=e["result"]==3
        elif kind=="observed_disagreement":
            f=restore_fact(e["fact"])
            old,new=seen[x],trial["shared",x]
            key=f.context.key
            assert tape.moves[id(new)]==((key.t,key.was,key.try_),)
            assert old["trace"][:key.t]==new["trace"][:key.t]
            assert (old["result"],new["result"])==(f.nominal,f.actual)
            common["review_pair_"+relation(f.actual,f.nominal)]+=1
            discovered.append(f)
        elif kind=="allowance":
            permit=e
            assert set(seen)==set(e["review"])|set(e["reserve"])
            assert not set(e["review"])&set(e["reserve"])
            common["matched_per_arm_allowance"]+=e["count"]
        elif kind=="question":
            assert (a,x) not in asked and (a,x) not in trial
            assert e["slot"]==len(pay[a]) and x in permit["pool"]
            assert e["nominal"]==seen[x]["result"]
            p=e["read"]
            k=e["context"]["key"]
            assert seen[x]["trace"][k["t"]]["at"]["action"]==k["was"]
            assert seen[x]["trace"][k["t"]]["at"]["x"]==e["context"]["x"]
            assert x in p["considered"][e["family"]]
            g=slots[a]
            g["question_"+e["family"]]+=1
            g["different_from_same_book_v299"]+=(x,e["context"])!=(p["plain"]["case"],p["plain"]["context"])
            g["directed"]+=p["targeted"]
            if p["contrast"]:
                assert p["contrast"]["candidate_count"]>0
                assert p["contrast"]["favoring"]["value"]>0>=p["contrast"]["opposing"]["value"]
            asked[a,x]=e
        elif kind=="received":
            f=restore_fact(e["fact"])
            q=asked.pop((a,x))
            raw=trial[a,x]
            k=f.context.key
            assert f.state==e["sign"] and (f.nominal,f.actual)==(seen[x]["result"],raw["result"])
            assert tape.moves[id(raw)]==((k.t,k.was,k.try_),)
            assert seen[x]["trace"][:k.t]==raw["trace"][:k.t]
            g=slots[a]
            out=relation(f.actual,f.nominal)
            g["paired_"+out]+=1
            g["new_cuts_on_question_key"]+=max(0,e["alternatives_after"]-e["alternatives_before"])
            if e["use_before"]!=e["use_after"]:
                g["updated_use_at_tested_condition"]+=1
                g["withdrawn_at_tested_condition"]+=e["use_before"]
                if q["read"]["targeted"]:
                    changes.append(dict(question=q,received=e))
            p=q["read"]["contrast"]
            if p is not None:
                g["contested_reply"]+=1
                g["contested_"+out]+=1
                g["pooled_brier"]+=brier(p["pooled_actual"],f.actual)
                g["mixture_brier"]+=brier(p["expected_actual"],f.actual)
                u=p["favoring"]["predicted_result"][f.actual]
                v=p["opposing"]["predicted_result"][f.actual]
                g["actual_more_predicted_by_use"]+=u>v
                g["actual_more_predicted_by_nonuse"]+=u<v
            pay[a].append(f)
        elif kind=="selection":
            q=e["choice"]
            arm=arms[a]
            phase=e["phase"]
            arm[phase+"_"+q["role"]]+=1
            panel[a][phase]=q
            incumbent=q["profiles"]["current"]
            good={k for k,v in q["profiles"].items() if v!=incumbent and
                  all(s&t==t for s,t in zip(v,incumbent,strict=True))}
            assert good==set(q["admissible"])
    assert not asked and all(len(pay[a])==permit["count"] for a in slots)
    assert len(held)==len(c["zones"])*c["held_each"] and set(held).isdisjoint(seen)
    ref=Reference((v for r in seen.values() for v in visit(b,r)),c["neighbors"])
    old=Head(Scope(origin,earlier,c["neighbors"]),ref,True)
    pulse=Head(Scope(origin,(*earlier,*discovered),c["neighbors"]),ref,True)
    common["keys_cut_only_after_real_whole_draft_reply"]=sum(
        len(m.alternatives)>1 and (k not in old.models or len(old.models[k].alternatives)==1)
        for k,m in pulse.models.items())
    common["lives_with_fresh_cut"]=int(common["keys_cut_only_after_real_whole_draft_reply"]>0)
    for a,g in arms.items():
        g["retained_new"]=panel[a]["whole"]["role"]=="derived" and panel[a]["recheck"]["role"]=="current"
    assert len(set(held)&set(seen))==0
    for x,h in held.items():
        basis=h["shared","held_basis"]
        baseline=basis["result"]
        inherited=h["shared","held_inherited"]
        common["basis_both"]+=baseline==3
        common["inherited_both"]+=inherited["result"]==3
        masked=h["masked","held_proposal"]
        cut=h["scoped","held_proposal"]
        h0,h1=tape.moves[id(masked)],tape.moves[id(cut)]
        if h0!=h1:
            t=min(p[0] for p in (*h0,*h1))
            assert basis["trace"][:t]==masked["trace"][:t]==cut["trace"][:t]
            g=arms["scoped"]
            group="replaced" if h0 and h1 else "new_edit" if h1 else "did_not_copy"
            state=relation(cut["result"],masked["result"])
            g["scoping_"+group+"_"+state]+=1
            g["different_action_from_masked"]+=1
            tag=(group,state)
            arg=dict(case=x,baseline=baseline,masked=masked["result"],scoped=cut["result"],
                     masked_edit=h0,scoped_edit=h1,retained=g["retained_new"])
            if state!="same" and (tag not in ex or arg["retained"]>ex[tag]["retained"]):
                ex[tag]=arg
        for a,g in arms.items():
            proposal=h[a,"held_proposal"]
            live=h[a,"held_live"]
            edit=tape.moves[id(proposal)]
            assert len(edit)<=1
            outcome=relation(proposal["result"],baseline)
            g["held_proposal_both"]+=proposal["result"]==3
            g["draft_vs_basis_"+outcome]+=1
            g["draft_edit"]+=bool(edit)
            g["draft_edit_"+outcome]+=bool(edit)
            g["held_live_both"]+=live["result"]==3
            g["held_live_vs_signed_"+relation(live["result"],h["signed","held_live"]["result"])]+=1
            g["held_live_vs_scoped_"+relation(live["result"],h["scoped","held_live"]["result"])]+=1
            if g["retained_new"]:
                assert live["trace"]==proposal["trace"]
                g["retained_new_act"]+=bool(edit)
                if edit and outcome=="gain":
                    k=edit[0]
                    watch=next((p for p in changes if (p["received"]["use_after"]
                               and tuple(p["question"]["context"]["key"].values())==k)),None)
                    if a=="directed" and watch and not pairing:
                        pairing.append(dict(case=x,baseline=baseline,new=proposal["result"],edit=k,
                                            **watch,whole=panel[a]["whole"],recheck=panel[a]["recheck"]))
    return dict(seed=seed,index=i,source=z["source"],common=common,probes=slots,arms=arms,
                examples=[dict(kind=k,outcome=v,**r) for (k,v),r in ex.items()],linked=pairing,
                changed_question_examples=changes[:4],totals=z["totals"])


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=start["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/k)==h for k,h in start["inputs"].items())
    src,previous,bg,_,_=inputs(c)
    assert encode(src)==start["sources"] and encode(previous)==start["prior"] and bg==start["background"]
    book={a:book_excluding(bg,a) for a in {s["history"]["seed"] for s in src}}
    seed=c["seed_start"]
    jobs=[(seed+i,i,src[q["source"]],q,book[src[q["source"]]["history"]["seed"]],c)
          for i,q in enumerate(previous)]
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{j[0]}.json.gz" for j in jobs}
    total,common=Counter(),Counter()
    probes,arms=defaultdict(Counter),defaultdict(Counter)
    records=[]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for r in pool.map(audit,jobs):
            total.update(r.pop("totals"))
            common.update(r["common"])
            for k,g in r["probes"].items():
                probes[k].update(g)
            for k,g in r["arms"].items():
                arms[k].update(g)
            records.append(r)
            if len(records)%30==0:
                print(len(records),"lives reconciled",flush=True)
    assert total==end["totals"]
    summary=dict(lives=len(records),common=common,probes=probes,arms=arms,totals=total)
    write(out/"summary.json",summary)
    write(out/"per_life.json",records)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
