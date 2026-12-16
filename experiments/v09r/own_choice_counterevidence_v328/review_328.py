
"""Independent plant dynamics and same-prefix proof of real changed actions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_328 import ARMS, C, HERE, MODES, OUT, REPO, Drive, actual, judges, question
from run_328 import digest, jobs, normalize, read, recover, rr, shared_prefix, study, write
from review_327 import Tape, physical, when_changed, relation

REL=("gain","loss","trade","same")
AN=HERE/"analysis1"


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


def verify_fact(a,b,r):
    q=question(r["q"])
    t=q.frame.now.tick
    shared_prefix(a,b,t)
    assert q.frame.now.root==a["case"] and q.frame.now.current==tuple(a["trace"][t]["at"]["x"])
    assert a["trace"][t]["at"]["action"]==q.frame.now.action!=q.action==b["trace"][t]["at"]["action"]
    assert (a["result"],b["result"])==(r["native"],r["changed"])
    assert r["steps"]==[len(a["trace"]),len(b["trace"])]
    return q


def score(c,pool,phase,w,d,chosen,ex):
    a=pool["revise"]
    current=pool["current"]
    kept=pool.get("installed",pool[chosen])
    assert kept["trace"]==pool[chosen]["trace"] and kept["result"]==pool[chosen]["result"]
    updated=actual(a,d)
    for m,b in pool.items():
        k=f"{phase}_{m}"
        c[k+"_both"]+=b["result"]==3
        c[k+"_deadline"]+=bool(b["result"]&1)
        c[k+"_integrity"]+=bool(b["result"]&2)
        c[k+"_steps"]+=len(b["trace"])
        same=relation(b["result"],current["result"])
        c[f"{k}_vs_current_{same}"]+=1
        old=actual(b,d)
        if old:
            c[k+"_acting"]+=1
            c[k+"_late"]+=old["at"]>old["origin"]
            c[k+"_picked_other_than_raw"]+=old["action"]!=old["belief"]["raw_best"]
        if m in ("revise","current","installed"):
            continue
        rel=relation(a["result"],b["result"])
        c[f"{phase}_revision_compared_{m}_{rel}"]+=1
        t=when_changed(a,b)
        if t is None:
            continue
        c[f"{phase}_revision_changed_{m}_{rel}"]+=1
        aa=bool(updated and updated["at"]==t)
        bb=bool(old and old["at"]==t)
        assert aa or bb
        kind="same_site_replacement" if aa and bb else "new_act_first" if aa else "comparison_acts_first"
        key=f"{phase}_{m}_{kind}_{rel}"
        c[key]+=1
        ex.setdefault(key,dict(wave=w,root=a["case"],tick=t,
                               actions=(a["trace"][t]["at"]["action"],b["trace"][t]["at"]["action"]),
                               revise=updated,comparison=old,
                               outcomes={l:r["result"] for l,r in pool.items()},
                               costs={l:len(r["trace"]) for l,r in pool.items()}))
    if phase=="panel" and chosen!="current":
        act=actual(kept,d)
        if act:
            c[f"adopted_panel_{chosen}_real_action"]+=1
            if act["action"]!=act["belief"]["raw_best"]:
                key=f"adopted_panel_{chosen}_replacement_{relation(kept['result'],current['result'])}"
                c[key]+=1
                ex.setdefault(key,dict(wave=w,root=kept["case"],decision=act,
                                      before=current["result"],after=kept["result"]))


def summarize(z):
    c=Counter()
    e={}
    panels=defaultdict(dict)
    chosen={}
    installed=[]
    for n in z["events"]:
        k,r=n["kind"],n.get("role")
        if k=="import":
            c["exact_scope_imported_own"]+=n["matched_selected"]
            c["exact_scope_imported_own_inadequate"]+=n["selected_losses"]
            c["exact_scope_imported_probes"]+=n["matched_trials"]
        elif k=="cycle":
            w=n["wave"]
            depth=len(installed)
            store={}
            branches={}
        elif k=="run":
            c["episodes"]+=1
            c["steps"]+=len(n["trace"])
            c["paid_"+r.split("_",1)[0]]+=len(n["trace"])
            if r in ("self_base","self_chosen","probe_base","probe_alt"):
                store[n["case"],r]=n
                if r=="self_chosen":
                    c["practiced_whole_candidate"]+=1
            elif r.startswith("branch_"):
                t,b=map(int,r.split("_")[1:])
                branches[n["case"],t,b]=n
                c["physical_hypothesis_paths"]+=1
            elif r=="ordinary":
                for j,mode in enumerate(installed):
                    act=actual(n,j)
                    if act:
                        c[f"ordinary_use_{mode}"]+=1
                        if act["action"]!=act["belief"]["raw_best"]:
                            key=f"ordinary_use_replacement_{mode}"
                            c[key]+=1
                            e.setdefault(key,dict(wave=w,root=n["case"],actual=act,outcome=n["result"]))
            elif r.startswith(("panel_","held_")):
                phase,mode=r.split("_",1)
                panels[w,phase,depth,n["case"]][mode]=n
        elif k=="probe_fact":
            row=n["record"]
            root=row["q"]["frame"]["now"]["root"]
            verify_fact(store[root,"probe_base"],store[root,"probe_alt"],row)
            c["probe_facts"]+=1
        elif k=="own_fact":
            a=n["record"]
            own=a["fact"]
            root=own["q"]["frame"]["now"]["root"]
            base,chosen_path=(store[root,x] for x in ("self_base","self_chosen"))
            qq=verify_fact(base,chosen_path,own)
            act=actual(chosen_path,depth)
            assert act["at"]==qq.frame.now.tick and act["action"]==qq.action==n["before"]
            assert act["belief"]["raw"]==a["raw"] and act["belief"]["value"]==a["performed"]
            if n["asked"]:
                assert own["changed"]!=3 and relation(own["changed"],own["native"])!="gain"
            c["selected_facts"]+=1
            rel=relation(own["changed"],own["native"])
            c[f"selected_{rel}"]+=1
            c["selected_predicted_sum"]+=a["performed"]
            c["selected_observed_sum"]+=1 if rel=="gain" else 0 if rel=="same" else -1
            if n["before"]!=n["after"]:
                kind="withdrew" if n["after"] is None else "changed_action"
                c[f"own_answer_{kind}"]+=1
                e.setdefault(f"own_answer_{kind}",dict(root=root,wave=w,answer=n,relation=rel))
        elif k=="question":
            q=n
            assert own==q["original"]
            c["questions_after_actual_failure"]+=1
            c["same_action_other_time_available"]+=q["options"]["time"]>0
            assert q["options"]["action"]>0
            for kind in ("action","time"):
                a,b=(q["chosen"][mode][kind] for mode in ARMS)
                assert bool(a)==bool(b)==bool(q["options"][kind])
                if a:
                    c[f"queries_disagree_{kind}"]+=a["q"]!=b["q"]
                    c[f"queries_reversal_{kind}"]+=a["judgment"]["reversal"]
        elif k=="answer":
            row=n["record"]
            axis,arm=n["axis"],n["arm"]
            asked=q["chosen"][arm][axis]
            assert row["q"]==asked["q"]
            t=row["q"]["frame"]["now"]["tick"]
            b=row["q"]["action"]
            orig=question(own["q"])
            ready=verify_fact(store[root,"self_base"],branches[root,t,b],row)
            if axis=="action":
                assert ready.frame==orig.frame and b!=orig.action
            else:
                assert ready.key==orig.key and t!=orig.frame.now.tick
            assert row["native"]==own["native"]
            rel,base_rel=(relation(row["changed"],x) for x in (own["changed"],own["native"]))
            c[f"{arm}_{axis}_answered"]+=1
            c[f"{arm}_bill_steps"]+=row["steps"][1]
            c[f"{arm}_{axis}_versus_failed_{rel}"]+=1
            c[f"{arm}_{axis}_versus_normal_{base_rel}"]+=1
            if rel=="gain" and base_rel=="gain":
                c[f"{arm}_{axis}_beats_both"]+=1
                e.setdefault(f"{arm}_{axis}_beats_both",dict(question=q,answer=n))
            if arm=="coverage":
                active=q["chosen"]["active"][axis]
                aa=active["q"]["frame"]["now"]["tick"]
                aa1=active["q"]["action"]
                outcome=branches[root,aa,aa1]["result"]
                c[f"active_vs_coverage_{axis}_{relation(outcome,row['changed'])}"]+=1
        elif k=="adopt":
            m=n["decision"]["role"]
            chosen[w]=m
            c["adopt_"+m]+=1
            if m!="current":
                installed.append(m)
    for (w,phase,d,root),row in panels.items():
        score(c,row,phase,w,d,chosen[w],e)
    return dict(seed=z["seed"],source=z["source_seed"],counts=c,examples=e)


def one(job):
    i,k,*args=job
    ps,plan,tag,p,nom,tried,own,parent=recover(i,*args)
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,k,tag,parent)
    tape=Replay(z)
    row=study(tape,ps,plan,tag,p,nom,tried,own,C,k,run=tape.run)
    assert normalize(row)=={k:v for k,v in z.items() if k not in ("index","seed","source_seed")}
    return summarize(z)


def main():
    AN.mkdir()
    start,out=(json.loads((OUT/f"{k}.json").read_bytes()) for k in ("start","exit"))
    assert start["contract"]==C and out["code"]==0
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        rows=list(pool.map(one,jobs()))
    c=Counter()
    for z in rows:
        c.update(z["counts"])
    for k in ("episodes","steps"):
        assert c[k]==out["totals"][k]
    assert c["exact_scope_imported_own"]==505 and c["exact_scope_imported_own_inadequate"]==112
    assert c["active_action_answered"]==c["coverage_action_answered"]==c["questions_after_actual_failure"]
    assert c["active_time_answered"]==c["coverage_time_answered"]==c["same_action_other_time_available"]
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])
    for s,roles in (("panel",("current",*MODES)),("held",("current",*MODES,"installed"))):
        for m in roles:
            assert sum(c[f"{s}_{m}_vs_current_{v}"] for v in REL)==n*C[s+"_each"],(s,m)
        for m in MODES:
            if m!="revise":
                assert sum(c[f"{s}_revision_compared_{m}_{v}"] for v in REL)==n*C[s+"_each"]
    by_life={}
    for m in ("current","raw","pooled","veto","coverage","installed"):
        d=[r["counts"]["held_revise_both"]-r["counts"][f"held_{m}_both"] for r in rows]
        by_life[m]=dict(more=sum(u>0 for u in d),less=sum(u<0 for u in d),same=sum(u==0 for u in d),net=sum(d))
    write(AN/"summary.json",dict(counts=c,held_by_life=by_life,declared_inputs=len(start["inputs"])))
    write(AN/"per_life.json",rows)
    print(*(c[k] for k in ("episodes","steps","selected_facts","questions_after_actual_failure",
                          "held_revise_both","held_current_both")),flush=True)


if __name__=="__main__":
    main()
