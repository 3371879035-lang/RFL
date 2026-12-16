"""Bind every routed held trajectory to the actual unbroken member trajectory."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from run_311 import (C,OLD310,REPO,HERE,V310,OUT,Case,Choice,frame,known,questions,training,
                     digest,normalize,read,rr,select,write)
from audit_296 import physical,relation
from rfl_recurrence import subset_value


def fact(rec):
    return Case(rec["root"],tuple(rec["frame"]),tuple(rec["outcomes"]))


def check_fork(row,choice):
    meta=row["fork"]
    if meta:
        t,m=meta["tick"],meta["member"]
        steps=rr(row).trace
        assert len(set(meta["actions"]))>1
        assert list(frame(steps[t].at.x,steps[:t],meta["actions"]))==meta["view"]
        assert choice.read(tuple(meta["view"]))==m
        assert steps[t].at.action==meta["actions"][m]


def from_archive(parent,roles):
    for row in reversed(parent["events"]):
        if row["kind"]=="adopt":
            assert roles[0]==row["decision"]["role"]
            break
    histories=defaultdict(list)
    for row in parent["events"]:
        if row["kind"]=="cycle":
            histories.clear()
        elif row["kind"]=="run" and row["role"].startswith("panel_"):
            histories[row["role"][6:]].append(row)
    return [v for p in zip(*(histories[j] for j in roles),strict=True) if (v:=known(p))]


def held_check(held,n,stat,examples,s,w,r,models):
    members=[held[f"member_{i}"] for i in range(n)]
    report=known(members)
    f,g=held["fixed"],held["context"]
    for row in held.values():
        if report is None:
            assert row["fork"] is None and row["trace"]==members[0]["trace"]
            assert row["result"]==members[0]["result"]
        else:
            fork=row["fork"]
            j=fork["member"]
            assert fork["view"]==list(report.frame)
            assert row["trace"]==members[j]["trace"] and row["result"]==members[j]["result"]
    for k,v in held.items():
        stat["both_"+k]+=v["result"]==3
    stat["held"]+=1
    stat["factual_forks"]+=report is not None
    outcomes=[v["result"] for v in members]
    stat["at_least_one_member_both"]+=3 in outcomes
    stat["no_member_both"]+=3 not in outcomes
    stat["all_member_endings_same"]+=len(set(outcomes))==1
    can=any(subset_value(f["result"],y)>0 for y in outcomes)
    stat["opportunity_vs_fixed"]+=can
    stat["found_opportunity_vs_fixed"]+=can and subset_value(f["result"],g["result"])>0
    stat["missed_opportunity_vs_fixed"]+=can and subset_value(f["result"],g["result"])<=0
    for tag in ("fixed","member_0","installed"):
        o=held[tag]
        rel=relation(g["result"],o["result"])
        stat["context_vs_"+tag+"_"+rel]+=1
        stat["context_vs_"+tag+"_trajectory_change"]+=g["trace"]!=o["trace"]
        if tag=="fixed" and report and f["fork"]["member"]!=g["fork"]["member"]:
            stat["different_choice"]+=1
            stat["different_choice_before_first_step"]+=g["fork"]["tick"]==0
            stat["different_choice_after_common_prefix"]+=g["fork"]["tick"]>0
            examples.setdefault("context_vs_fixed_"+rel,dict(seed=s,wave=w,case=r,
                actual_fixed=f["fork"],actual_context=g["fork"],fixed_end=f["result"],context_end=g["result"],
                all_endings=outcomes,model=asdict(models["context"])))


def inspect(job):
    i,s=job
    z=read(OUT/"data"/f"{s}.json.gz")
    former=read(V310/"run1/data"/f"{OLD310['seed_start']+i}.json.gz")
    assert (z["seed"],z["index"],z["source_seed"])==(s,i,former["seed"])
    n=len(z["menu"])
    assert n==len(z["original_roles"]) and len(set(z["original_roles"]))==n
    mem=from_archive(former,z["original_roles"])
    assert normalize(list(map(asdict,mem)))==z["archive"]
    current=Choice(0)
    token="inherited"
    stats={}
    examples={}
    costs=Counter()
    for e in z["events"]:
        kind=e["kind"]
        if kind=="cycle":
            w=e["wave"]
            assert e["current"]==token and e["world"]==C["worlds"][w]
            stats[w]=count=Counter()
            samples,trial={},[]
            held,panels=defaultdict(dict),defaultdict(list)
        elif kind=="run":
            role,r=e["role"],e["case"]
            physical(e,z["worlds"][str(r)])
            costs.update({"episodes":1,"steps":len(e["trace"]),role:1})
            count["held_steps" if role.startswith("held_") else "panel_steps" if role.startswith("panel_")
                  else "practice_steps"]+=len(e["trace"])
            if role=="ordinary":
                check_fork(e,current)
                samples[r]=e
                count["ordinary_routed_from_retained_context"]+=(
                    token.endswith(":context") and current.axis is not None and e["fork"] is not None)
                count["ordinary_retained_context_chose_alternate"]+=(
                    token.endswith(":context") and current.axis is not None and
                    bool(e["fork"] and e["fork"]["member"]!=0))
                if token.endswith(":context") and e["fork"] is not None:
                    examples.setdefault("continued_current",dict(seed=s,wave=w,current=token,fork=e["fork"],outcome=e["result"]))
            elif role=="trial":
                trial.append(e)
            elif role.startswith("panel_"):
                key=role[6:]
                check_fork(e,models[key])
                panels[key].append(e)
            elif role.startswith("held_"):
                key=role[5:]
                readout=Choice(int(key[-1])) if key.startswith("member_") else current if key=="installed" else models[key]
                check_fork(e,readout)
                held[r][key]=e
                if len(held[r])==n+3:
                    held_check(held[r],n,count,examples,s,w,r,models)
        elif kind=="questions":
            fixed,local,_=training(mem)
            q=questions(samples,mem,fixed,local,C["question_roots"],s+w)
            assert e["roots"]==list(q) and e["consensus"]==asdict(fixed) and e["local"]==asdict(local)
            waiting=iter(q)
            count["questions"]+=len(q)
        elif kind=="answer":
            r=e["case"]
            assert r==next(waiting)
            source=samples[r]
            a=source["fork"]
            assert e["reused"]==a["member"] and all(b["case"]==r for b in trial)
            d={b["fork"]["member"]:b for b in trial}
            assert a["member"] not in d and len(d)==len(trial)==n-1
            d[a["member"]]=source
            for j,b in d.items():
                check_fork(b,Choice(j))
                assert all(b["fork"][k]==a[k] for k in ("tick","view","actions"))
            result=known([d[j] for j in range(n)])
            assert result==fact(e["fact"])
            trial.clear()
            mem.append(result)
            count["real_pair_has_gain_vs_inherited"]+=any(v>0 for v in result.effects())
            count["real_pair_has_loss_vs_inherited"]+=any(v<0 for v in result.effects())
        elif kind=="models":
            assert next(waiting,None) is None and trial==[]
            f,g,loo=training(mem)
            models={"current":current,"fixed":f,"context":g}
            tokens=e["tokens"]
            assert e["models"]=={k:asdict(v) for k,v in models.items()}
            assert e["loo"]==list(loo) and e["roots"]==len(mem) and tokens["current"]==token
            count["condition_proposed"]+=g.axis is not None
            count["fixed_nondefault"]+=f.default!=0
        elif kind=="adopt":
            d=e["decision"]
            p={k:tuple(v["result"] for v in trial) for k,trial in panels.items()}
            c={k:sum(len(v["trace"]) for v in trial) for k,trial in panels.items()}
            assert normalize(select(p,c,d["priority"]))==d
            chosen=d["role"]
            token,current=tokens[chosen],models[chosen]
            assert token==e["chosen"]
            count["retain_"+chosen]+=1
            if chosen=="context":
                assert current.axis is not None
                examples.setdefault("retained_context",dict(seed=s,wave=w,token=token,model=asdict(current),
                     verdict=d,case_changes=[dict(case=b["case"],before=a["result"],after=b["result"],branch=b["fork"])
                                      for a,b in zip(panels["current"],panels[chosen]) if a["result"]!=b["result"]]))
    assert token==z["final"] and costs==z["counts"]
    return dict(seed=s,phases=stats,counts=costs,examples=examples)


def main():
    dest=HERE/"analysis1"
    dest.mkdir()
    meta=json.loads((OUT/"start.json").read_bytes())
    end=json.loads((OUT/"exit.json").read_bytes())
    assert end["code"]==end["parameter_updates"]==0 and all(digest(REPO/p)==h for p,h in meta["inputs"].items())
    rows=[]
    stats=defaultdict(Counter)
    counts=Counter()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for v in pool.map(inspect,meta["seeds"]):
            rows.append(v)
            counts.update(v["counts"])
            for w,g in v["phases"].items():
                stats[w].update(g)
    assert counts==end["totals"]
    write(dest/"summary.json",dict(lives=len(rows),inputs=len(meta["inputs"]),totals=counts,phases=stats))
    write(dest/"per_life.json",rows)


if __name__=="__main__":
    main()
