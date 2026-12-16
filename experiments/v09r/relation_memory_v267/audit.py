"""Verify actual outcomes and which previously performed cell pairs influenced a rewrite."""
from collections import Counter
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import gzip,hashlib,json
from memory import C,ARMS,V266
from revision import V265,Policy,plan,strategy,category,dlt,offered,learn_receipts,infer

HERE=Path(__file__).resolve().parent
S=spec_from_file_location("read_v266_for_compared_receipts",V266/"audit.py")
E=module_from_spec(S);S.loader.exec_module(E)
R=E.R;V=ARMS[:2];H=C["horizon"]

def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)
def obj(p):return json.loads(p.read_bytes())
def as_json(v):return json.loads(json.dumps(v,allow_nan=False))
def structure(x):return None if not x else [x[k] for k in ("from","to","test")]
def safe(d):return 1 in d and -1 not in d

def inspect(z,stats,shared):
    n=Counter(lives=1);original=read(V265/"run2/data"/f'{z["source"]}.json.gz')
    chosen=next(k for k in C["source_order"] if original["kept"][k]);assert chosen==z["selected"]
    assert z["expression"]==original["methods"][chosen]["proposal"]
    assert all(z[k]==original[k] for k in ("macro","scope"))
    org=Policy(original["actor_id"][chosen+"_kept"],z["macro"]);assert as_json(org.state())==z["initial"]
    policy={m:org for m in ARMS};forward={m:[] for m in V};experiment={m:{} for m in V}
    last={m:None for m in V};commits={m:0 for m in V};used={m:set() for m in V}
    examples=[];seenwire=False;wiring=z["wiring"]
    if wiring:n.update(native_comparisons=1,native_comparison_steps=wiring["actual"]["steps"])

    def check_capture(cap,out,phase,region):
        d={r["id"]:r for k in ("ordinary","searches") for r in cap[k]}
        assert len(d)==len(cap["ordinary"])+len(cap["searches"])
        assert [x["task"] for x in out]==[r["id"] for r in cap["ordinary"]]+[r["id"] for r in cap["searches"] if r["point"]]
        for x in d.values():
            before=x["prefix"];extra=x["alternatives"];a=x["point"]
            assert x["at"]==len(before) and x["steps"]==len(before)+len(extra)-int(bool(extra and a))
            assert x["map"] in (range(90101,90109) if region=="original" else range(90109,90113))
            if a:
                assert R.applies(z["expression"],a["atoms"]) and not x["complete"]
                assert R.values(a["public"])==a["atoms"][10:] and a["atoms"][130]==x["at"]
            if extra and a:assert extra[-1]==before[-1]
            if x["complete"]:R.physical(before,H)
        body=[d for q in out for d in q["results"].values()]
        n.update({phase+"_prefix_steps":sum(x["steps"] for x in d.values()),phase+"_runs":len(body),
                  phase+"_suffix_steps":sum(e["steps"] for e in body),phase+"_tasks":len(out)})
        return d
    def check_run(frame,act,s,client):
        assert act["actor"]==client and act["steps"]==len(act["suffix"])
        pp=frame["prefix"]+act["suffix"];R.physical(pp,H)
        assert act["req"]==[not pp[-1][-2],any(x[3] for x in pp)]
        if s is None:assert act["chosen"] is None and not act["suffix"] and not frame["point"]
        else:assert frame["point"] and plan(act["chosen"])==s
        q={}
        for t in act["triggers"]:
            if t["explicit"]:assert t["t"]==0 and t["word"]==list(s[0])
            else:assert s[1] and t["t"]>=20 and t["word"]==z["macro"]
            q.update({t["t"]+i:v for i,v in enumerate(t["word"]) if t["t"]+i<len(act["suffix"])})
        assert q=={i:j for i,j,k in act["slots"]}
        for i,j,k in act["slots"]:assert act["suffix"][i][0]==(k%8+j%8)%8+8*(j//8)

    def play_check(d,o,actors):
        for e in o:
            r=d[e["task"]];x=r["point"]
            for m,out in e["results"].items():
                a=actors[m];check_run(r,out,a.at(x["atoms"]) if x else None,a.id)

    assert len(z["life"])==C["cycles"]
    for c,k in enumerate(z["life"]):
        assert c==k["cycle"] and as_json({m:q.state() for m,q in policy.items()})==k["before"]
        stage="original" if c<C["change_cycle"] else "shifted";assert stage==k["stage"]
        d=check_capture(k["capture"],k["played"],"deployment",stage);n["cycles"]+=1
        play_check(d,k["played"],policy)
        p={x["task"]:x["results"] for x in k["played"]}
        if wiring and wiring["task"] in p:
            base=p[wiring["task"]]["kept_frozen"]
            assert base["suffix"]==wiring["actual"]["trace"] and base["req"]==wiring["actual"]["req"]
            seenwire=True
        for tid,step in p.items():
            orig=step["kept_frozen"]
            for m,q in step.items():
                s=stats[m];y=category(dlt(orig["req"],q["req"]))
                s.update(deploy=1,deploy_succeeded=int(all(q["req"])),deploy_fix=int(y==2),deploy_harm=int(y==0),
                         changed_trace=int(q["suffix"]!=orig["suffix"]))
                if m in V and q["suffix"]!=orig["suffix"]:used[m].add(policy[m].id)
        hypothesis={};shadow=None
        for m in V:
            t=stats[m];new=[];cap=C["deployment"]["diagnoses_per_arm"]
            needs=[a for a,rows in p.items() if d[a]["point"] is not None and not all(rows[m]["req"])]
            events=k["practice"][m];assert [q["id"] for q in events]==needs[:cap]
            n.update({m+"_diagnoses":len(events),m+"_practice_runs":3*len(events),
                      m+"_practice_steps":sum(q["run"]["steps"] for e in events for q in e["grid"][1:])})
            for e in events:
                a=e["id"];previous=p[a][m];frame=d[a];x=frame["point"]
                assert e["policy"]==policy[m].id and e["cycle"]==c and e["atoms"]==x["atoms"] and e["go"]==x["public"]["go"]
                assert e["grid"][0]["run"]==previous
                before=plan(previous["chosen"]);alternative=offered(e["atoms"],e["go"],before,org.origin,forward[m]+new)
                cells=[before,strategy(before[0],not before[1]),strategy(alternative,before[1]),strategy(alternative,not before[1])]
                assert plan(e["current"])==before and org.origin in cells and len(set(cells))==4
                for i,(item,arg) in enumerate(zip(e["grid"],cells,strict=True)):
                    assert plan(item["strategy"])==arg and item["cell"]==i
                    check_run(frame,item["run"],arg,policy[m].id if i==0 else policy[m].id+f"/actual-test{i}")
                for j,l in ((0,1),(2,3)):
                    assert e["grid"][j]["run"]["suffix"][:20]==e["grid"][l]["run"]["suffix"][:20]
                assert e["signs"]==[dlt(previous["req"],row["run"]["req"]) for row in e["grid"]]
                new+=learn_receipts(e,"current",org.origin,c)
            assert as_json(new)==k["new"][m]
            request=sorted({(plan(e["from"]),plan(e["to"])) for e in new if e["y"]==2})
            out=[]
            if m=="relations":
                for before in experiment[m].values():
                    d0={plan(a["strategy"]):a for a in before["grid"]}
                    for a,b in request:
                        if a==plan(before["current"]) or a not in d0 or b not in d0:continue
                        i,j=d0[a],d0[b];diff=dlt(i["run"]["req"],j["run"]["req"])
                        out.append(dict(id=f'{before["id"]}/recorded/{i["cell"]}-{j["cell"]}',
                            atoms=before["atoms"],cycle=before["cycle"],**{"from":a,"to":b},reference=a,
                            source_policy=before["policy"],anchor_reply=i["run"]["req"],alternative_reply=j["run"]["req"],
                            delta=diff,y=category(diff),recorded_cells=[i["cell"],j["cell"]]))
            assert as_json(out)==k["retrieval"][m]["reverse"]
            assert len({x["id"] for x in out})==len(out)
            for e in events:
                assert e["id"] not in experiment[m]
                experiment[m][e["id"]]=e
            forward[m]+=new
            simple=infer(forward[m],c);full=infer(forward[m]+out,c)
            change=structure(simple)!=structure(full)
            assert as_json(simple)==k["retrieval"][m]["forward"] and change==k["retrieval"][m]["changed"]
            assert as_json(full)==k["proposal"][m]
            hypothesis[m]=full
            if m=="relations" and change:shadow=simple
            t.update(proposed=int(full is not None),reused=len(out),older_harm=sum(x["y"]==0 for x in out),
                     reused_across_maps=sum(x["cycle"]<C["change_cycle"]<=c for x in out),
                     proposals_changed=int(change),kept=int(k["kept"][m]))
            if k["kept"][m]:
                commits[m]+=1;old=last[m]
                if old and plan(old["from"])==plan(full["to"]) and plan(old["to"])==plan(full["from"]):
                    t.update(accepted_reversals=1,reversal_unconditional=int(full["test"] is None))
                last[m]=full
        v=k["validation"];candidates={m:policy[m].rewrite(x) for m,x in hypothesis.items() if x is not None}
        if v is None:assert not candidates and shadow is None and not any(k["kept"].values())
        else:
            wanted={}
            for m in V:
                if m in candidates or (m=="relations" and shadow is not None):wanted[m+"/before"]=policy[m]
                if m in candidates:wanted[m+"/proposal"]=candidates[m]
            draft=policy["relations"].rewrite(shadow) if shadow is not None else None
            assert as_json(draft.state() if draft else None)==v["shadow"]
            if draft:wanted["relations/forward_shadow"]=draft
            assert as_json({m:x.state() for m,x in candidates.items()})==v["proposed"]
            nd=check_capture(v["capture"],v["played"],"validation",stage)
            assert not (set(nd)&set(d));play_check(nd,v["played"],wanted)
            for m in V:
                results=[q for r in v["played"] for q in dlt(r["results"][m+"/before"]["req"],r["results"][m+"/proposal"]["req"])] if m in candidates else []
                assert k["kept"][m]==safe(results)
            if draft:
                n.update(shadow_runs=len(v["played"]),shadow_steps_included=sum(q["results"]["relations/forward_shadow"]["steps"] for q in v["played"]))
                s=shared;s["cycles"]+=1
                sh=[];me=[];whole=[]
                name="relations/proposal" if "relations" in candidates else "relations/before"
                for row in v["played"]:
                    x=row["results"];base=x["relations/before"];fwd=x["relations/forward_shadow"];here=x[name]
                    dd=dlt(fwd["req"],here["req"]);before=dlt(base["req"],fwd["req"]);award=dlt(base["req"],here["req"])
                    sh+=before;me+=award
                    s.update(task_outputs=1,relation_vs_shadow_fix=int(category(dd)==2),
                             relation_vs_shadow_harm=int(category(dd)==0),
                             different_trace=int(fwd["suffix"]!=here["suffix"]))
                    if dd!=[0,0]:whole.append(dict(task=row["task"],map=nd[row["task"]]["map"],
                         current=base["req"],forward=fwd["req"],relation=here["req"],delta=dd))
                s.update(shadow_pass=int(safe(sh)),relation_pass=int(safe(me)),
                         only_shadow_pass=int(safe(sh) and not safe(me)),only_relation_pass=int(safe(me) and not safe(sh)))
                if whole:examples.append(dict(seed=z["seed"],cycle=c,stage=stage,old_look=k["retrieval"]["relations"]["reverse"],
                           forward=shadow,relation=hypothesis["relations"],kept=k["kept"]["relations"],
                           shadow_pass=safe(sh),different_tasks=whole))
        policy.update({m:candidates[m] for m,h in k["kept"].items() if h})
        assert as_json({m:v.state() for m,v in policy.items()})==k["after"]
    assert (not wiring or seenwire) and as_json({m:p.state() for m,p in policy.items()})==z["final"]
    for m in V:
        stats[m].update(modified_lives=int(bool(commits[m])),multi_adopted_lives=int(commits[m]>=2),
                        multi_changed_deployed=int(len(used[m])>=2))
    for region,e in z["held"].items():
        q=check_capture(e["capture"],e["played"],"held",region);play_check(q,e["played"],policy)
        norm={x["id"] for x in e["capture"]["ordinary"]}
        for row in e["played"]:
            k=region+("_ordinary" if row["task"] in norm else "_focal")
            base=row["results"]["kept_frozen"]
            for m,out in row["results"].items():
                r=stats[m];h=category(dlt(base["req"],out["req"]))
                r.update({k+"_tests":1,k+"_success":int(all(out["req"])),k+"_fix":int(h==2),k+"_harm":int(h==0),
                         k+"_changed":int(base["suffix"]!=out["suffix"])})
    return n,examples

def main():
    p=HERE/"run1";m=obj(p/"native.json");s=obj(p/"start.json")
    assert m["exit"]==m["optimizer_steps"]==0 and m["inputs"]==len(s["pins"])
    for p0,h in s["pins"].items():
        with Path(p0).open("rb") as o:assert hashlib.file_digest(o,"sha256").hexdigest()==h
    total=Counter();results={m:Counter() for m in ARMS};compare=Counter();examples=[]
    for i,k,r in s["queue"]:
        seed=C["seed_start"]+10*i+r;z=read(p/"data"/f"{seed}.json.gz")
        assert (z["seed"],z["source"],z["selected"],z["replicate"])==(seed,C["source_low"]+i,k,r)
        a,x=inspect(z,results,compare);total.update(a);examples+=x
    assert dict(total)==m["counts"] and sum(v for k,v in total.items() if k.endswith("_steps"))==m["steps"]
    q=HERE/"analysis1";q.mkdir()
    for name,v in (("summary",dict(native=m,roles=results,same_facts=compare)),("shadows",examples)):
        with (q/(name+".json")).open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)
    print(json.dumps(dict(native=m["steps"],roles=results,same_facts=compare),indent=2))
if __name__=="__main__":main()
