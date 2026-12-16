
"""Stored-path verification and comparisons of actual changed decisions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import log
import json

from run_327 import ARMS, C, HERE, MODES, OUT, REPO, Drive
from run_327 import digest, jobs, normalize, read, recover, rr, shared_prefix, study, write
from rfl_reopen_on_evidence_v327 import label
from audit_296 import physical, relation
from review_320 import Tape

AN=HERE/"analysis1"
REL=("gain","loss","trade","same")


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


def judges(row,depth):
    return [q for r in row["route"] for q in r["talk"] if q["layer"]==depth]


def actual(row,depth):
    a=[x for x in judges(row,depth) if x["reserved"]]
    assert len(a)<=1
    return a[0] if a else None


def when_changed(a,b):
    for t,x in enumerate(a["trace"]):
        if t>=len(b["trace"]):
            raise AssertionError("Unequal horizon without a different action")
        if x["at"]["action"]!=b["trace"][t]["at"]["action"]:
            shared_prefix(a,b,t)
            return t
    assert a["trace"]==b["trace"] and a["result"]==b["result"]
    return None


def score(c,pools,s,w,d,chosen,ex):
    a,b= pools["learned"],pools["one"]
    base=pools["current"]
    kept=pools.get("installed",pools[chosen])
    assert kept["trace"]==pools[chosen]["trace"] and kept["result"]==pools[chosen]["result"]
    for m,z in pools.items():
        k=f"{s}_{m}"
        c[k+"_both"]+=z["result"]==3
        c[k+"_deadline"]+=bool(z["result"]&1)
        c[k+"_integrity"]+=bool(z["result"]&2)
        c[k+"_steps"]+=len(z["trace"])
        c[k+"_against_current_"+relation(z["result"],base["result"])]+=1
        if m=="current":
            continue
        moves=judges(z,d)
        u=actual(z,d)
        c[k+"_considered"]+=bool(moves)
        c[k+"_checked_again"]+=len(moves)>1
        c[k+"_changed"]+=u is not None
        c[k+"_changed_late"]+=bool(u and u["at"]>u["origin"])
        if m in ("learned","installed"):
            continue
        rel=relation(a["result"],z["result"])
        c[f"{s}_learned_compared_to_{m}_{rel}"]+=1
        if (t:=when_changed(a,z)) is not None:
            c[f"{s}_learned_differs_{m}_{rel}"]+=1
            ex.setdefault(f"{s}_learned_differs_{m}_{rel}",dict(
                wave=w,root=a["case"],at=t,outcomes={j:q["result"] for j,q in pools.items()},
                lengths={j:len(q["trace"]) for j,q in pools.items()},
                first=judges(a,d)[:1],learner=actual(a,d),other=actual(z,d)))
    aa,bb=judges(a,d),judges(b,d)
    assert bool(aa)==bool(bb)
    if aa:
        assert aa[0]==bb[0] and len(bb)==1
        if not aa[0]["reserved"]:
            c[s+"_matching_initial_defer"]+=1
            if (u:=actual(a,d)) is not None:
                assert u["at"]>u["origin"] and when_changed(a,b)==u["at"]
                c[f"{s}_actual_reopen_"+relation(a["result"],b["result"])]+=1
            else:
                assert a["trace"]==b["trace"]
        else:
            assert a["trace"]==b["trace"]
    if s=="panel" and chosen!="current" and (u:=actual(kept,d)) and u["at"]>u["origin"]:
        rel=relation(kept["result"],base["result"])
        c[f"adopted_{chosen}_late_{rel}"]+=1
        ex.setdefault(f"adopted_{chosen}_late_{rel}",dict(wave=w,root=base["case"],actual=u,
                                                          result=kept["result"],current=base["result"]))


def summarize(z):
    c=Counter()
    e={}
    banks=defaultdict(dict)
    selected={}
    installed=[]
    for n in z["events"]:
        k,r=n["kind"],n.get("role")
        if k=="cycle":
            w=n["wave"]
            depth=len(installed)
            diagnostics={}
            variants={}
        elif k=="question":
            q=n
            root=q["root"]
            a,b=q["arms"]["active"],q["arms"]["cover"]
            c["questions"]+=1
            c["questions_"+q["source"]]+=1
            c["questions_times_or_action_disagree"]+=(a["early"],a["late"])!=(b["early"],b["late"])
            c["questions_reversed_clock_and_live"]+=a["criterion"]["reverses"]
            if q["source"]=="after_failure":
                assert diagnostics[root]["result"]!=3
        elif k=="unresolved":
            c["no_matched_times_"+n["source"]]+=1
        elif k=="reply":
            root=n["root"]
            arm=n["arm"]
            assert root==q["root"] and n["source"]==q["source"]
            a=q["arms"][arm]
            new=n["trials"]
            assert [x["question"] for x in new]==[a["early"],a["late"]]
            assert [x["forecast"] for x in new]==a["forecasts"]
            source=diagnostics[root]
            keys=[]
            for tr,gap in zip(new,n["log_evidence"],strict=True):
                f=tr["question"]["frame"]
                t,b=f["now"]["tick"],tr["question"]["action"]
                x=variants[root,t,b]
                shared_prefix(source,x,t)
                assert x["trace"][t]["at"]["action"]==b!=source["trace"][t]["at"]["action"]
                assert (source["result"],x["result"])==(tr["native"],tr["alternative"])
                assert tr["steps"]==[len(source["trace"]),len(x["trace"])]
                k0=f["now"]["action"],b,f["now"]["current"][-1]
                assert k0[0]==source["trace"][t]["at"]["action"]
                keys.append((t,k0))
                y=label(tr["alternative"],tr["native"])
                j=tr["native"]
                assert gap==log(tr["forecast"][1][j][y])-log(tr["forecast"][0][j][y])
                c[f"{arm}_evidence_live"]+=gap>0
                c[f"{arm}_evidence_clock"]+=gap<0
                c[f"{arm}_log_evidence"]+=gap
                c[f"{arm}_attempt_{relation(tr['alternative'],tr['native'])}"]+=1
                c[f"{arm}_charged_steps"]+=tr["steps"][1]
            assert keys[0][0]<keys[1][0] and keys[0][1]==keys[1][1]
            rel=relation(new[1]["alternative"],new[0]["alternative"])
            c[f"{arm}_late_vs_early_{rel}"]+=1
            e.setdefault(f"{arm}_late_vs_early_{rel}",dict(question=q,answer=n))
            c[f"{arm}_answered"]+=1
        elif k=="updated":
            assert n["root"]==q["root"]
            for arm,data in n["recommendations"].items():
                for j,(a,b) in enumerate(zip(q["arms"][arm]["previous"],data,strict=True)):
                    c[f"{arm}_recommendation_changed"]+=a[0]!=b[0]
                    c[f"{arm}_trust_changed"]+=abs(a[1]-b[1])>1e-12
                    if a[0]!=b[0]:
                        e.setdefault(f"{arm}_recommendation_changed",dict(question=q,result=n,location=j))
        elif k=="run":
            c["episodes"]+=1
            c["steps"]+=len(n["trace"])
            c["cost_"+r.split("_",1)[0]]+=len(n["trace"])
            if r=="diagnose_current":
                diagnostics[n["case"]]=n
            elif r.startswith("trial_"):
                t,b=map(int,r.split("_")[1:])
                variants[n["case"],t,b]=n
                c["physical_trial_paths"]+=1
            elif r=="ordinary":
                c["ordinary_both"]+=n["result"]==3
                for j,mode in enumerate(installed):
                    a=actual(n,j)
                    if a and a["at"]>a["origin"]:
                        c[f"ordinary_late_{mode}"]+=1
                        e.setdefault(f"ordinary_late_{mode}",dict(wave=w,root=n["case"],outcome=n["result"],
                                                                 first=judges(n,j)[0],actual=a))
            elif r.startswith(("panel_","held_")):
                s,m=r.split("_",1)
                banks[w,s,depth,n["case"]][m]=n
        elif k=="adopt":
            m=n["decision"]["role"]
            c["adopt_"+m]+=1
            selected[w]=m
            if m!="current":
                installed.append(m)
    for (w,s,d,_),pools in banks.items():
        score(c,pools,s,w,d,selected[w],e)
    return dict(seed=z["seed"],source=z["source_seed"],counts=c,examples=e)


def one(job):
    i,k,*args=job
    ps,plan,tag,p,parent=recover(i,*args)
    z=read(OUT/"data"/f"{k}.json.gz")
    assert (z["index"],z["seed"],z["initial"],z["source_seed"])==(i,k,tag,parent)
    a=Replay(z)
    row=study(a,ps,plan,tag,p,C,k,run=a.run)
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
    n=C["life_count"]*len(C["worlds"])*len(C["zones"])
    for s,modes in (("panel",("current",*MODES)),("held",("current",*MODES,"installed"))):
        for m in modes:
            assert sum(c[f"{s}_{m}_against_current_{r}"] for r in REL)==n*C[s+"_each"],(s,m)
    for k in ("episodes","steps"):
        assert c[k]==out["totals"][k]
    assert c["questions"]==c["active_answered"]==c["cover_answered"]
    assert sum(c[f"held_actual_reopen_{r}"] for r in REL)==c["held_learned_changed_late"]
    comparison={}
    for m in ("current","one","clock","live","even","coverage","installed"):
        a=[z["counts"]["held_learned_both"]-z["counts"][f"held_{m}_both"] for z in rows]
        comparison[m]=dict(more=sum(v>0 for v in a),less=sum(v<0 for v in a),same=sum(v==0 for v in a),net=sum(a))
    write(AN/"summary.json",dict(counts=c,held_by_life=comparison,declared_inputs=len(start["inputs"])))
    write(AN/"per_life.json",rows)
    print(*(c[k] for k in ("episodes","steps","questions","held_learned_changed_late","held_learned_both","held_current_both")),flush=True)


if __name__=="__main__":
    main()
