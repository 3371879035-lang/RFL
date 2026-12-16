"""Read-only, post-hoc mechanism questions. No learner/simulator import or new trial."""
import csv,gzip,json
from collections import Counter
from pathlib import Path
import numpy as np
from readout import TAB,TWO,L,R,fit,SH
P=Path(__file__).resolve().parent
def prop(x):return None if x==0 else {"on_bits":SH[(x-1)//4],"bias":1+(x-1)%4,"command":-(1+(x-1)%4)%5}
def checked_selection(stream,support,arm):
    d=stream["inquiries"][0];hist=stream["events"];read={};z=Counter()
    for q in d["query"]:
        k=q["at"];ids,lo=fit(hist[:k],read);n=len(ids)
        choices={("job",x):(x,0) for x in support};recent={}
        for e in reversed(hist[lo:k]):
            if e[2]==0 and e[0] not in read:recent.setdefault(e[1],e[0])
        choices.update({("read",eid):(x,1) for x,eid in recent.items()})
        key=(q["kind"],hist[q["ref"]][1] if q["kind"]=="job" else q["ref"])
        assert key in choices
        if arm!="ordinary":
            scores={}
            for act,(x,sc) in choices.items():
                v=TWO[x,ids] if sc==0 else TAB[x,L[ids]]
                counts=Counter(v.tolist());scores[act]=n*n-sum(k*k for k in counts.values())
            mx=max(scores.values())
            assert q["dis"]==scores[key]
            if arm=="active":assert scores[key]==mx
            else:assert scores[key]>0 or mx==0
            z["positive_choices"]+=int(mx>0);z["max_chosen_when_positive"]+=int(mx>0 and scores[key]==mx)
        else:assert q["kind"]=="job" and q["dis"] is None
        z[q["kind"]]+=1
        if q["kind"]=="read":read[q["ref"]]=q["value"]
    end=d["pairs"][-1][1]+1;z["jobs_to_first"]+=end;z["failed_jobs_to_first"]+=sum(e[3]!=e[4] for e in hist[:end])
    assert end+z["read"]==29
    return z
world=list(csv.DictReader((P/"analysis1/world.csv").open(encoding="utf8",newline="")))
idx={(int(d["seed"]),int(d["side"])):d["last_all16"]=="True" for d in world if d["family"]=="twins" and d["model"]=="active"}
pick=None;badcase=None;wo=Counter();tots={a:Counter() for a in ("active","random_info","ordinary")}
for file in sorted((P/"run1/data").glob("0_*.gz")):
    with gzip.open(file,"rt",encoding="utf8") as f:h=json.load(f)
    seed=h["seed"];sup=h["support"];swap=h["swapped_later"]
    for n,side in enumerate(h["sides"]):
        for arm in tots:tots[arm].update(checked_selection(side["arms"][arm],sup,arm))
        a=side["arms"]["active"];ev=a["events"]
        if not swap:continue
        ok=idx[seed,n];wo["complete" if ok else "incomplete"]+=1
        if ok:continue
        change=a["live"][1];inc=a["inquiries"][-1];k=inc["nomination_after"]
        p=inc["decision"];target=a["first"]["prog"][::-1];j=target[0]*133+target[1]
        seen={e["ref"]:e["value"] for incident in a["inquiries"] for e in incident["query"] if e["kind"]=="read"}
        ids,lo=fit(ev[:k],seen);current,start=fit(ev[change:k],seen)
        assert start==0 and j in current and len(ids)==1
        if p["candidate"]!=target:
            key="wrong_unique_excludes_current"
            assert lo<change and j not in ids and p["candidate"]==p["after"]
            wo["current_only_unique_among_wrong"]+=int(len(current)==1)
            # At the last nomination, which earlier observable fact actually rules out the now-right program?
            violates=[]
            for f in ev[lo:change]:
                eid,x,s,g,y,cp,ce=f
                pred=(g+(TAB[x,target[0]]+cp if s!=2 else 0)+(TAB[x,target[1]]+ce if s!=1 else 0))%5
                m=(g+TAB[x,target[0]]+cp)%5
                if y!=pred or (eid in seen and seen[eid]!=m):violates.append(eid)
            assert violates
            later=[ev[t] for t in a["live"][inc["live"]+1:]]
            wo["wrong_without_later_live_failure"]+=int(bool(later) and all(e[3]==e[4] for e in later))
            if badcase is None:badcase=dict(seed=seed,side=n,change_event=change,last_nomination_after=k,retained_from=lo,previous_real_event_blocking_now_correct=violates,retained_candidates=len(ids),candidates_using_only_actual_postchange_facts=len(current),decision=p,actual_target=target,visible_later_live=later)
        else:
            key="right_candidate_missing_witness"
            denied=[d for d in (0,1) if p["after"][d]!=target[d]]
            assert denied and all(p["trial_verdict"][d]=="no_positive_test" and all(TAB[x,target[d]]==TAB[x,p["before"][d]] for x in inc["panel"]) for d in denied)
        wo[key]+=1
    if pick is None and swap and all(idx[seed,i] for i in (0,1)):
        sideout=[]
        for i,side in enumerate(h["sides"]):
            a=side["arms"]["active"];ev=a["events"];inc=a["inquiries"][0];x=sup[0]
            details=[{"live":s["live"],"event":ev[s["trigger"]],"candidate":s["decision"]["candidate"],
                      "conditional_command":[prop(r) for r in s["decision"]["candidate"]],"after":s["decision"]["after"],
                      "pairs_at_incident":[[ev[j],ev[k]] for j,k in s["pairs"][:3]],"fit":s["fit"],"panel":s["panel"]} for s in a["inquiries"]]
            sideout.append(dict(initial=ev[:5],first_queries=inc["query"],first_query_source_facts=[ev[q["ref"]] for q in inc["query"]],
                inquiries=details,first_live_after_switch=ev[a["live"][1]],first_eval_at_incident={"goals":[(seed+3*x+s)%5 for s in range(3)],"own":a["first"]["out"][x],"transferred":h["cross"][i]["out"][x]}))
        pick=dict(selection="First ascending swapped seed with both sides passing all initial and final individual-service contracts in the active arm; illustration only.",seed=seed,support=sup,heldout=h["holdout"],sides=sideout)
def put(name,obj):
    with (P/"analysis1"/name).open("x",encoding="utf8") as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
assert all(sum(z[k] for k in ("read","job"))==256*6 for z in tots.values())
put("choices_and_drift.json",{"initial_twin_worlds_per_arm":256,"first_inquiry":tots,"swapped_worlds":wo,"drift_reconstruction":"Post-hoc oracle cut by true change event on the very same stored public facts, not an input or a new intervention."})
put("illustrations.json",{"paired_success":pick,"first_incomplete_with_excluded_truth":badcase})
print(json.dumps({"choices":tots,"drift":wo,"example":pick["seed"],"unresolved":badcase["seed"]}))
