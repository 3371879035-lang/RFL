"""Trace retained composition from independent raw contrasts through actual action."""
from collections import Counter, defaultdict
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import gzip
import hashlib
import json

from compose_policy import (V271,Policy,WholePractice,capture_pairs,capture_pilot,choose,code,fit,
                            preference,propose,schedule)
from applicability import Memory
from revision import V265,dlt,learn_receipts,plan

HERE=Path(__file__).resolve().parent
C=json.loads((HERE/"contract.json").read_bytes());A=C["arms"];L=A[:-1];M="compose";H=C["horizon"]
sp=spec_from_file_location("native_storage_reader_v271",V271/"audit.py")
R0=module_from_spec(sp);sp.loader.exec_module(R0)
R=R0.R;canon=R0.canon;paired=R0.pair


def load(p):return json.loads(p.read_bytes())


def gz(p):
    with gzip.open(p,"rt",encoding="utf8") as h:return json.load(h)


def condition(t,x):
    if t is None:return True
    i,j,threshold,flag=t
    return (2*(x[i]-(x[j] if j>=0 else 0))<=threshold)==bool(flag)


def interpret(a,x):
    def single(r,g):
        return plan(r["to"]) if r and plan(r["from"])==g and condition(r["test"],x) else g
    g=plan(a["origin"])
    for r in a["rules"]:
        if r.get("kind")!="relative":
            g=single(r,g)
            continue
        w=single(r["default"],g);v=single(r["other"],g)
        changes=sum(condition(q["test"],x) for q in r["cases"] if list(map(plan,q["pair"]))==[w,v])
        assert changes<=1
        g=v if changes else w
    return g


def review(z,tally,combined,same_panel,held,ongoing,examples):
    old=gz(V265/"run2/data"/f'{z["source"]}.json.gz')
    flavor=next(x for x in C["source_order"] if old["kept"][x])
    assert old["eligible"] and z["style"]==flavor and z["original_rule"]==old["methods"][flavor]["proposal"]
    assert all(z[k]==old[k] for k in ("macro","scope"))
    start=Policy(old["actor_id"][flavor+"_kept"],z["macro"])
    assert canon(start.state())==z["initial"]
    live={m:start for m in A};mem={m:Memory() for m in L};history={m:[] for m in L};book={m:WholePractice() for m in L}
    count=Counter(lives=1);seen=set();past_duals=[];compound_ids={}

    def check(raw,trace,identity,word):
        path=raw["prefix"]+trace["suffix"];R.physical(path,H)
        assert trace["steps"]==len(trace["suffix"]) and trace["actor"]==identity
        assert trace["req"]==[not path[-1][-2],any(q[3] for q in path)]
        assert (plan(trace["chosen"]) if trace["chosen"] is not None else None)==word
        if word is None:
            assert raw["complete"] and not raw["point"] and not trace["suffix"]
        elif raw["point"] is None:
            raise AssertionError("selected a continuation without actual eligibility")
        slots={}
        for b in trace["triggers"]:
            if b["explicit"]:assert b["t"]==0 and tuple(b["word"])==word[0]
            else:assert word[1] and b["t"]>=20 and b["word"]==z["macro"]
            slots.update({i+b["t"]:p for i,p in enumerate(b["word"]) if i+b["t"]<trace["steps"]})
        assert slots=={i:a for i,a,b in trace["slots"]}
        assert all(trace["suffix"][i][0]==(b%8+a%8)%8+8*(a//8) for i,a,b in trace["slots"])

    def capture(k,p,region):
        a=[r for m in ("ordinary","searches") for r in p[m]];keys={v["id"] for v in a}
        assert len(keys)==len(a) and not keys&seen
        seen.update(keys)
        for r in a:
            trace,b,x=r["prefix"],r["alternatives"],r["point"]
            assert r["steps"]==len(trace)+len(b)-int(bool(b and x)) and r["at"]==len(trace)
            assert r["map"] in (range(90109,90113) if region=="shift" else range(90101,90109))
            if r["complete"]:R.physical(trace,H)
            if x:
                assert not r["complete"] and x["atoms"][10:]==R.values(x["public"])
                assert x["atoms"][130]==r["at"] and R.applies(z["original_rule"],x["atoms"])
                if b:assert b[-1]==trace[-1]
        count[k+"_prefix_steps"]+=sum(r["steps"] for r in a)
        return {r["id"]:r for r in a}

    def panel(k,cap,region,results,programs):
        raw=capture(k,cap,region)
        assert [r["id"] for r in cap["ordinary"]]+[r["id"] for r in cap["searches"] if r["point"]]==[
            q["task"] for q in results]
        for d in results:
            r=raw[d["task"]];x=r["point"]
            assert set(d["results"])==set(programs)
            for m,o in d["results"].items():
                p=programs[m];w=interpret(p.state(),x["atoms"]) if x else None
                if x:assert p.at(x["atoms"])==w
                check(r,o,p.id,w)
        runs=[a for b in results for a in b["results"].values()]
        count.update({k+"_tasks":len(results),k+"_runs":len(runs),k+"_suffix_steps":sum(a["steps"] for a in runs)})
        return raw

    for t,c in enumerate(z["life"]):
        region="old" if t<C["switch_to_new"] else "shift" if t<C["return_to_old"] else "return"
        assert (c["cycle"],c["layout"])==(t,region) and canon({m:a.state() for m,a in live.items()})==c["before"]
        count["cycles"]+=1
        raw=panel("deployment",c["capture"],region,c["deployed"],live)
        actual={r["task"]:r["results"] for r in c["deployed"]}
        public=[(k,raw[k]["point"]["atoms"]) for k in actual if raw[k]["point"]]
        for k,r in actual.items():
            for m,v in r.items():paired(ongoing[region][m],r["kept_frozen"],v)
            if raw[k]["point"] and live[M].id in compound_ids:
                ex,d=compound_ids[live[M].id];atoms=raw[k]["point"]["atoms"]
                ordinary=interpret(d.state(),atoms)
                if ordinary!=plan(r[M]["chosen"]):
                    ex["uses_later"]+=1
                    if "later_example" not in ex:
                        ex["later_example"]=dict(cycle=t,task=k,actual=r[M]["chosen"],requirements=r[M]["req"],
                                                 ordinary_suggestion_not_executed=ordinary)

        primary={};rival={}
        for m in L:
            ready=[(raw[k],actual[k][m]) for k,_ in public if not all(actual[k][m]["req"])]
            fresh=[];records=c["diagnostics"][m];st=tally[m]
            assert len(records)==min(len(ready),C["deployment"]["diagnoses_per_arm"])
            for d in records:
                s=choose(ready,live[m],start.origin,history[m]+fresh,mem[m],t,public,book[m])
                assert canon(s)==d["selection"]
                j=next(j for j,(r,_) in enumerate(ready) if r["id"]==s["chosen"]["id"])
                r,b=ready.pop(j);e=d["event"];choices=s["chosen"]["menu"]
                assert e["id"]==r["id"] and e["cycle"]==t and e["policy"]==live[m].id
                assert e["atoms"]==r["point"]["atoms"] and e["go"]==r["point"]["public"]["go"]
                assert e["grid"][0]["run"]==b and plan(e["current"])==choices[0]
                for j,(x,step) in enumerate(zip(e["grid"],choices,strict=True)):
                    assert x["cell"]==j and plan(x["strategy"])==step
                    check(r,x["run"],live[m].id+f"/answer{j}" if j else live[m].id,step)
                ans=mem[m].receive(e,s["chosen"]["expect"]);assert canon(ans)==d["reply"]
                fresh.extend(learn_receipts(e,"current",start.origin,t))
                after,_=fit(mem[m],history[m],fresh,t,book[m]);y=tuple(x["label"] for x in ans)
                assert code(after)==next(q for lab,_,q in s["preanswer"] if lab==y)
                assert canon(code(after))==d["derived"]
            a,_=fit(mem[m],history[m],fresh,t,book[m]);b,_=fit(mem[m],history[m],fresh,t,None)
            primary[m]=a;rival[m]=b if b is not None and code(b)!=code(a) else None
            assert canon(primary[m])==c["primary"][m] and canon(rival[m])==c["rival"][m]
            history[m].extend(fresh)
            count.update({m+"_packets":len(records),m+"_tests":3*len(records),
                m+"_diagnostic_steps":sum(p["run"]["steps"] for e in records for p in e["event"]["grid"][1:])})
            st.update(questions=len(records),primary=int(a is not None),rival=int(rival[m] is not None))

        waiting={m:[] for m in L};selected={m:"primary" for m in L};new=None
        v=c["pilot"]
        assert bool(v)==bool(any(primary.values()) or any(rival.values()))
        if v:
            rp=capture("pilot",v["capture"],region)
            acts=[x for x in v["capture"]["searches"] if x["point"]]
            for m in L:
                cur=live[m];p=cur.rewrite(primary[m]);q=cur.rewrite(rival[m]) if rival[m] else None
                pairset={"current":cur,"primary":p,"rival":q}
                ss,opts=schedule(acts,cur,p,q,C["pilot"]["comparisons_per_arm"],True)
                f=v["batch"][m];plays=f["played"]
                assert f["options"]==canon(opts) and canon(ss)==[{k:v for k,v in x.items() if k!="runs"} for x in plays]
                outcomes=[]
                for x in plays:
                    r=rp[x["task"]];a=r["point"]["atoms"]
                    for k,b,u in zip(x["roles"],x["runs"],x["outputs"],strict=True):
                        ref=pairset[k];w=interpret(ref.state(),a)
                        assert plan(u)==w
                        check(r,b,ref.id,w)
                    if x["roles"]==["primary","rival"]:
                        outcomes+=dlt(x["runs"][0]["req"],x["runs"][1]["req"])
                selected[m]="rival" if 1 in outcomes and -1 not in outcomes else "primary"
                waiting[m]=capture_pilot(t,plays,rp)
                if m==M:
                    new=propose(cur,primary[m],rival[m],selected[m],plays,rp,book[m],t)
                    if new:
                        # Proof via both physically seen outcomes, not labels or receipt metadata.
                        truth={r["id"]:r for r in past_duals+waiting[m]}
                        for case in new["cases"]:
                            rows={r["id"]:r for r in case["rows"]};q=tuple(map(plan,case["pair"]))
                            for key,r in rows.items():
                                rec=truth[key];stored=plan(rec["from"]),plan(rec["to"])
                                assert stored in (q,q[::-1]) and r["cycle"]==rec["cycle"]<=t
                                v=dlt(rec["before"],rec["after"])
                                assert r["delta"]==(v if stored==q else [-z for z in v])
                                assert r["side"]==condition(case["test"],rec["atoms"])
                            assert case["fresh_other"] and all(rows[i]["cycle"]==t and rows[i]["side"] and
                                  preference(rows[i]["delta"])==2 for i in case["fresh_other"])
                            assert case["default_witness"] and all(not rows[i]["side"] and preference(rows[i]["delta"])==0
                                  for i in case["default_witness"])
                            combined.update(scope_cases=1,cases_with_fresh_both=int(any(
                                r["cycle"]==t and not r["side"] and preference(r["delta"])==0 for r in rows.values())))
                tally[m].update(pilot=len(plays),disputes=sum(r["roles"]==["primary","rival"] for r in plays),
                                global_rival=int(selected[m]=="rival"))
                count[m+"_pilot_suffix_steps"]+=sum(q["steps"] for e in plays for q in e["runs"])
        else:
            count["pilot_prefix_steps"]+=0
            for m in L:count[m+"_pilot_suffix_steps"]+=0
        assert c["chosen"]==selected and c["compound"]==canon(new)
        default={m:(rival if selected[m]=="rival" else primary)[m] for m in L}
        picked=dict(default)
        if new is not None:picked[M]=new
        candidate={m:live[m].rewrite(v) for m,v in picked.items() if v is not None}
        assert bool(c["validation"])==bool(candidate)
        accepted={m:False for m in L};written={m:[] for m in L}
        v=c["validation"]
        if v:
            all_p={}
            for m,p in candidate.items():
                all_p[m+"/before"]=live[m];all_p[m+"/candidate"]=p
            ordinary=live[M].rewrite(default[M])
            shadow=ordinary if new and default[M] is not None else None
            if shadow is not None:all_p[M+"/uncombined"]=shadow
            assert v["candidates"]==canon({m:a.state() for m,a in candidate.items()})
            assert v["shadow"]==canon(shadow.state() if shadow is not None else None)
            rv=panel("validation",v["capture"],region,v["played"],all_p)
            for m,p in candidate.items():
                increments=[d for x in v["played"] for d in dlt(x["results"][m+"/before"]["req"],x["results"][m+"/candidate"]["req"])]
                accepted[m]=1 in increments and -1 not in increments
                written[m]=capture_pairs(t,m,rv,v["played"],accepted[m])
                tally[m].update(validated=1,kept=int(accepted[m]),new_validation_harms=int(-1 in increments))
            extra=[]
            if new:
                c0=M+("/uncombined" if shadow is not None else "/before")
                both=set();changed=[];ds=[]
                alt=live[M].rewrite(new["other"])
                for w in v["played"]:
                    o=w["results"];a,b=o[c0],o[M+"/candidate"];x=rv[w["task"]]["point"]
                    paired(same_panel,a,b);ds+=dlt(o[M+"/before"]["req"],a["req"])
                    if shadow is not None:extra.append(a)
                    if x:
                        x=x["atoms"]
                        y=plan(b["chosen"]);d=interpret(ordinary.state(),x);other=interpret(alt.state(),x)
                        assert y in (d,other)
                        if d!=other:both.add("default" if y==d else "other")
                    if a["suffix"]!=b["suffix"]:
                        changed.append(dict(task=w["task"],default=a["req"],compound=b["req"],
                                            current=o[M+"/before"]["req"],different=[a["chosen"],b["chosen"]]))
                old_ok=1 in ds and -1 not in ds
                combined.update(proposed=1,adopted=int(accepted[M]),actual_paths_differ=int(bool(changed)),
                    chose_each_where_they_disagree=int(len(both)==2),
                    only_compound_keeps=int(accepted[M] and not old_ok),
                    only_default_keeps=int(old_ok and not accepted[M]),both_keep=int(accepted[M] and old_ok))
                ex=dict(seed=z["seed"],cycle=t,structure=new,raw_pilot=c["pilot"]["batch"][M]["played"],
                        true_validation_changes=changed,default_kept=old_ok,compound_kept=accepted[M],
                        chose_both=bool(len(both)==2),uses_later=0)
                examples.append(ex)
                if accepted[M]:compound_ids[candidate[M].id]=(ex,ordinary)
            count.update(shadow_runs=len(extra),shadow_steps_included=sum(a["steps"] for a in extra))
        assert c["kept"]==accepted and c["pilot_pairs"]==canon(waiting) and c["whole_pairs"]==canon(written)
        past_duals.extend(waiting[M]+written[M])
        for m in L:
            book[m].record(t,waiting[m]+written[m])
            if accepted[m]:live[m]=candidate[m]
            count.update({m+"_pilot_pairs":len(waiting[m]),m+"_whole_pairs":len(written[m])})
        assert canon({m:a.state() for m,a in live.items()})==c["after"]

    for region,v in z["held"].items():
        panel("held",v["capture"],region,v["played"],live)
        normal={r["id"] for r in v["capture"]["ordinary"]}
        for r in v["played"]:
            side=region+("_ordinary" if r["task"] in normal else "_focal")
            x=r["results"]
            for m,o in x.items():paired(held[side][m],x["kept_frozen"],o)
            paired(held[side]["compose_vs_winner"],x["winner"],x["compose"])
    assert canon({m:a.state() for m,a in live.items()})==z["final"]
    return count


def main():
    folder=HERE/"run1";native=load(folder/"native.json");start=load(folder/"start.json")
    assert native["exit"]==native["optimizer_steps"]==0 and len(start["pins"])==native["inputs"]
    for f,h in start["pins"].items():
        with Path(f).open("rb") as b:assert hashlib.file_digest(b,"sha256").hexdigest()==h
    roles={m:Counter() for m in L};composed=Counter();compare=Counter();cases=[]
    held=defaultdict(lambda:defaultdict(Counter));deployed=defaultdict(lambda:defaultdict(Counter));total=Counter()
    for j,(i,m,r) in enumerate(start["queue"],1):
        k=C["seed_start"]+10*i+r;z=gz(folder/"data"/f"{k}.json.gz")
        assert (z["seed"],z["style"],z["replicate"],z["source"])==(k,m,r,C["source_low"]+i)
        total.update(review(z,roles,composed,compare,held,deployed,cases))
        if j%4==0:print(j,"stored lives reviewed",flush=True)
    assert set(total)==set(native["counts"]) and dict(total)==native["counts"]
    assert sum(v for k,v in total.items() if k.endswith("_steps"))==native["steps"]
    out=HERE/"analysis1";out.mkdir()
    s=dict(native=native,roles=roles,composition=composed,same_panel=compare,held=held,deployed=deployed)
    for name,x in (("summary",s),("cases",cases)):
        with (out/(name+".json")).open("x",encoding="utf8") as f:json.dump(x,f,indent=2,allow_nan=False)
    print(json.dumps(s,indent=2))


if __name__=="__main__":
    main()
