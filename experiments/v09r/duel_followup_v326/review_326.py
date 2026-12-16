
"""Review actual matched paths, retained whole programs and cost from the stored stream."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_326 import ARMS, C, HERE, MODES, OUT, REPO, Drive, OBSERVE, CHANGE_FOLLOW
from run_326 import decision, digest, jobs, normalize, read, recover, rr, study, write
from rfl_duel_followup_v326 import dominance
from review_320 import Tape
from audit_296 import physical, relation

AN = HERE/"analysis1"
MATCH = ("marginal","masked","coverage","first_only")
REL = ("gain","loss","trade","same")


class Replay(Tape):
    def run(self,_,events,r,ps,plan,p,role):
        z=self.order.popleft()
        assert (z["case"],z["role"])==(r,role)
        physical(z,self.specs[str(r)])
        d=Drive(r,ps,plan,p)
        t=rr(z).trace
        for j,s in enumerate(t):
            assert d.act(j,s.at.x,s.at.base,t[:j])==s.at.action
        assert normalize(d.route)==z["route"] and d.fork==z["fork"]
        events.append(z)
        return z


def matched(a,b,depth):
    head=decision(a,depth,"entry")
    assert head==decision(b,depth,"entry")
    if head is None or head["program"] not in (OBSERVE,CHANGE_FOLLOW):
        assert a["trace"]==b["trace"] and a["result"]==b["result"]
        return None
    t=head["at"]+1
    assert a["trace"][:t]==b["trace"][:t]
    x,y=(decision(z,depth,"tail") for z in (a,b))
    assert (x is None)==(y is None)
    if x is None:
        assert a["trace"]==b["trace"] and a["result"]==b["result"]
        return None
    for key in ("at","opened","first","feedback","current","prior"):
        assert x[key]==y[key]
    assert x["at"]==t
    if x["action"]==y["action"]:
        assert a["trace"]==b["trace"] and a["result"]==b["result"]
    return head,x,y


def score(c,rows,d,w,s,selected,examples):
    base,a=rows["current"],rows["duel"]
    kept=rows["installed"] if s=="held" else rows[selected]
    assert kept["trace"]==rows[selected]["trace"] and kept["result"]==rows[selected]["result"]
    for m,r in rows.items():
        k=f"{s}_{m}"
        c[k+"_both"]+=r["result"]==3
        c[k+"_deadline"]+=bool(r["result"]&1)
        c[k+"_integrity"]+=bool(r["result"]&2)
        c[k+"_steps"]+=len(r["trace"])
        c[k+"_vs_current_"+relation(r["result"],base["result"])]+=1
        q=decision(r,d,"tail")
        c[k+"_opened"]+=bool(q and q["opened"])
        c[k+"_changed"]+=bool(q and q["prior"]!=q["action"])
        if q and q["opened"] and q["belief"] is not None:
            supported={b for b,v in q["belief"]["natural"] if v>1e-12}
            c[k+"_positive_"+str(len(supported))]+=1
            c[k+"_among_positives_matched"]+=any(
                u in supported and v in supported for u,v,_ in q["belief"]["matched"])
        if m not in ("duel","installed"):
            c[s+"_duel_vs_"+m+"_"+relation(a["result"],r["result"])]+=1
        if m in MATCH and (x:=matched(a,r,d)) is not None:
            h,u,v=x
            if u["opened"]:
                c[s+"_matched_open_"+m]+=1
            if u["action"]!=v["action"]:
                rel=relation(a["result"],r["result"])
                k=f"{s}_changed_vs_{m}_{rel}"
                c[k]+=1
                examples.setdefault(k,dict(wave=w,root=a["case"],first=h,duel=u,other=v,
                                            outcomes={j:z["result"] for j,z in rows.items()},
                                            steps={j:len(z["trace"]) for j,z in rows.items()}))
    if s=="panel" and selected!="current":
        q=decision(rows[selected],d,"tail")
        if q and q["prior"]!=q["action"]:
            c[f"retained_panel_{selected}_changed"]+=1
            rel=relation(kept["result"],base["result"])
            c[f"retained_panel_{selected}_changed_{rel}"]+=1
            examples.setdefault(f"retained_panel_{selected}_{rel}",dict(
                wave=w,root=base["case"],tested_tail=q,
                first=decision(kept,d,"entry"),outcome=kept["result"],current=base["result"]))


def summarize(z):
    c=Counter()
    ex={}
    banks=defaultdict(dict)
    retained=[]
    chosen={}
    for q in z["events"]:
        k,r=q["kind"],q.get("role")
        if k=="cycle":
            w=q["wave"]
            depth=len(retained)
            scouts={}
            paths={}
        elif k=="question":
            frame=q
            new=q["at"]
            root=new["site"]["root"]
            physical_before={}
            if q["source"]=="after_failure":
                assert scouts[root]["result"]!=3
            c["questions"]+=1
            c["questions_"+q["source"]]+=1
            a,b=(q["asks"][m][0] for m in ARMS)
            assert all(len(set(v))==2 and new["normal"] not in v for v in (a,b))
            c["query_selects_different_pair"]+=a!=b
            c["query_reversed"]+=q["asks"]["duel"][1]["reverses"]
            c["query_where_old_and_pair_differ"]+=q["readings"]["marginal"]!=q["readings"]["live"]
            c["query_where_mask_and_live_differ"]+=q["readings"]["masked"]!=q["readings"]["live"]
        elif k=="answer":
            assert q["root"]==frame["at"]["site"]["root"]
            for m in ARMS:
                different=q["recommended"][m]!=frame["previous"][m]
                c[m+"_changed_conclusion_on_own_trial"]+=different
                if different:
                    ex.setdefault(m+"_changes_on_own_trial",dict(question=frame,answer=q,actual=physical_before[m]))
        elif k=="duel":
            m=q["arm"]
            record=q["record"]
            root=record["next"]["site"]["root"]
            assert record["next"]==frame["at"] and record["pair"]==frame["asks"][m][0]
            e=(paths[root,q["natural_role"]],*(paths[root,b] for b in q["branches"]))
            assert tuple(t["result"] for t in e)==tuple(record["outcomes"])
            assert tuple(len(t["trace"]) for t in e)==tuple(record["steps"])
            t=record["next"]["site"]["tick"]+1
            assert e[0]["trace"][t]["at"]["action"]==record["next"]["normal"]
            assert all(j["trace"][:t]==e[0]["trace"][:t] for j in e[1:])
            assert tuple(j["trace"][t]["at"]["action"] for j in e[1:])==tuple(record["pair"])
            a,b,f=record["outcomes"]
            c[m+"_trial_pairs"]+=1
            c[m+"_arm_paid_steps"]+=sum(record["steps"][1:])
            c[m+"_duel_"+relation(b,f)]+=1
            c[m+"_strict_compare"]+=bool(dominance(b,f))
            c[m+"_different_goals"]+=b!=f
            for u in (b,f):
                c[m+"_tested_vs_natural_"+relation(u,a)]+=1
            physical_before[m]=record
        elif k in ("no_question","first_fact","rehearsal"):
            c[k]+=1
            if k=="no_question":
                c["unopened_"+q["source"]]+=1
        elif k=="run":
            c["episodes"]+=1
            c["steps"]+=len(q["trace"])
            c["paid_"+r.split("_",1)[0]]+=len(q["trace"])
            if r=="diagnose_current":
                scouts[q["case"]]=q
            if r in ("diagnose_current","first_trial") or r.startswith("probe_"):
                paths[q["case"],r]=q
            if r=="ordinary":
                c["ordinary_both"]+=q["result"]==3
                for i,m in enumerate(retained):
                    v=decision(q,i,"tail")
                    if v and v["prior"]!=v["action"]:
                        c["ordinary_reuses_"+m]+=1
                        ex.setdefault("ordinary_reuses_"+m,dict(wave=w,root=q["case"],
                                      first=decision(q,i,"entry"),tail=v,outcome=q["result"]))
            if r.startswith(("panel_","held_")):
                stage,role=r.split("_",1)
                banks[w,stage,depth,q["case"]][role]=q
        elif k=="adopt":
            m=q["decision"]["role"]
            chosen[w]=m
            c["adopt_"+m]+=1
            if m!="current":
                retained.append(m)
    for (w,phase,d,root),rows in banks.items():
        score(c,rows,d,w,phase,chosen[w],ex)
    return dict(seed=z["seed"],source=z["source_seed"],counts=c,examples=ex)


def one(job):
    i,k,*args=job
    ps,plan,tag,p,v,f,prior,parent=recover(i,*args)
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,k,tag,parent)
    a=Replay(z)
    row=study(a,ps,plan,tag,p,v,f,prior,C,k,run=a.run)
    assert normalize(row)=={k:v for k,v in z.items() if k not in ("index","seed","source_seed")}
    return summarize(z)


def main():
    AN.mkdir()
    start,done=(json.loads((OUT/f"{m}.json").read_bytes()) for m in ("start","exit"))
    assert start["contract"]==C and done["code"]==0
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    c=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        rows=list(pool.map(one,jobs()))
    for x in rows:
        c.update(x["counts"])
    assert c["questions"]==c["duel_trial_pairs"]==c["coverage_trial_pairs"]
    assert all(c[k]==done["totals"][k] for k in ("steps","episodes"))
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])
    for s,ms in (("panel",("current",*MODES)),("held",("current",*MODES,"installed"))):
        for m in ms:
            assert sum(c[f"{s}_{m}_vs_current_{v}"] for v in REL)==n*C[s+"_each"]
    delta={}
    for m in ("current","marginal","masked","coverage","first_only","direct","installed"):
        x=[r["counts"]["held_duel_both"]-r["counts"].get(f"held_{m}_both",0) for r in rows]
        delta[m]=dict(more=sum(v>0 for v in x),less=sum(v<0 for v in x),same=sum(v==0 for v in x),net=sum(x))
    write(AN/"summary.json",dict(counts=c,held_duel_delta_by_life=delta,inputs=len(start["inputs"])))
    write(AN/"per_life.json",rows)
    print(*(c[k] for k in ("episodes","steps","questions","held_duel_both","held_current_both")),flush=True)


if __name__=="__main__":
    main()
