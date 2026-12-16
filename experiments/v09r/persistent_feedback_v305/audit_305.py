"""Audit the real lifetime, conditional feedback, and actual installed policy continuity."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import log
import gzip
import json

from run_305 import (HERE,REPO,addr,describe,digest,donor_book,normalize,readfirst,restored,
                     snapshot,study,transformed,what_changed,write)
from dispatch import plant
from audit_296 import physical,relation
from audit_303_wire import Arena
from rfl_adaptive_practice import Second


class ShiftTape(Arena):
    def __init__(self,record):
        super().__init__(record)
        self.seed=record["seed"]
        self.mode="ordinary"
        self.count=Counter()

    def set_world(self,mode):
        self.mode=mode

    def allocate(self,offset,n,zone):
        q=super().allocate(offset,n,zone)
        for x in q:
            earlier=plant(self.seed,x,zone)
            actual=transformed(earlier,self.mode)
            assert normalize(asdict(actual))==self.worlds[str(x)]
            self.count[self.mode]+=1
            self.count["modified"]+=earlier.cutoff!=actual.cutoff
        return q


def inspect(job):
    s,i,source,old,c,donor=job
    with gzip.open(HERE/"run1/data"/f"{s}.json.gz","rt",encoding="utf8") as f:
        data=json.load(f)
    assert (data["seed"],data["index"],data["previous_seed"])==(s,i,old["previous_seed"])
    tape=ShiftTape(data)
    replay=study(tape,s,i,source,old,c,donor)
    assert normalize(replay)=={k:v for k,v in data.items() if k!="worlds"}
    assert not tape.ordered and all(not v for v in tape.by_root.values())
    anchor,h,_,_=restored(source,old,c,donor)
    installed=dict.fromkeys(c["arms"],normalize(describe(anchor)))
    stats={a:defaultdict(Counter) for a in c["arms"]}
    waves=defaultdict(Counter)
    basis,op,acted,signals,pending={}, {}, {}, {}, {}
    active,paid,panels,held= {}, Counter(),defaultdict(dict),defaultdict(dict)
    examples=[]
    wave=cycle=0
    budget=None
    qrows={}
    for e in data["events"]:
        kind,x=e["kind"],e.get("case")
        a=e.get("arm","shared")
        if kind=="cycle":
            if budget is not None:
                assert all(paid[b]==budget for b in c["arms"])
            wave=e["wave"]
            cycle=e["index"]
            budget=None
            paid.clear()
        elif kind=="held_bank":
            assert e["wave"]==wave
        elif kind=="run":
            physical(e,data["worlds"][str(x)])
            role=e["role"]
            group="hi" if data["worlds"][str(x)]["intake"]>=2 else "lo"
            if role.startswith("held"):
                held[wave,x][a]=(e["result"],group)
            else:
                for lane in (c["arms"] if a=="shared" else (a,)):
                    stats[lane][wave]["learning_steps"]+=len(e["trace"])
            if role=="ordinary_basis":
                basis[x]=e
                waves[wave]["basis_count_"+group]+=1
                waves[wave]["basis_both_"+group]+=e["result"]==3
            elif role=="ordinary_live":
                acted[a,x]=e
                b=basis[x]["result"]
                g=stats[a][wave]
                g["ordinary_count_"+group]+=1
                g["ordinary_both_"+group]+=e["result"]==3
                g["ordinary_vs_basis_"+group+"_"+relation(e["result"],b)]+=1
            elif role in ("probe_open","probe_tail"):
                assert a in active
                qrows[a]=e
            elif role.startswith("panel_"):
                panels[a,cycle].setdefault(role[6:],[]).append(e)
        elif kind=="reached":
            o=addr(h,basis[x])
            assert e["opening"]==normalize(asdict(o))
            f=readfirst(x,o,o.was,basis[x]["result"],basis[x])
            assert e["receipt"]==normalize(asdict(f))
            op[x]=o
            for lane in c["arms"]:
                signals[lane,x,o.was]=(f,basis[x])
        elif kind=="ordinary_observed":
            b=basis[x]
            o=op[x]
            d=acted[a,x]
            t=o.tick
            u,w=e["first"],e["second"]
            if w is None:
                f=readfirst(x,o,u,b["result"],d)
                assert b["trace"][:t]==d["trace"][:t] and what_changed(h.backbone,d)=={t:u}
                signals[a,x,u]=(f,d)
                answer=f
            else:
                f,pre=signals[a,x,u]
                assert pre["trace"][:t+1]==d["trace"][:t+1] and what_changed(h.backbone,d)=={t+1:w}
                answer=Second(x,f.response,w,f.ending,d["result"])
            assert normalize(asdict(answer))==e["receipt"]
            stats[a][wave]["ordinary_fact"]+=1
        elif kind=="joint_only":
            o=op[x]
            p=acted[a,x]
            assert (e["actual"],e["original"])==(p["result"],basis[x]["result"])
            assert what_changed(h.backbone,p)=={o.tick:e["first"],o.tick+1:e["second"]}
            assert e["regression"]==bool(e["original"]&~e["actual"])
            pending[a,x,e["first"]]=e
            stats[a][wave]["actual_whole_pending"]+=1
            stats[a][wave]["actual_pending_regression"]+=e["regression"]
        elif kind=="budget":
            budget=e["count"]
            assert budget==min(c["paid_each"],*e["preexisting"].values())
            waves[wave]["common_paid_each"]+=budget
        elif kind=="question":
            q=e["ideation"]
            x,u,w=q["root"],q["first"],q["second"]
            assert e["slot"]==paid[a] and x in e["window"] and normalize(asdict(op[x]))==q["opening"]
            if w is not None:
                assert signals[a,x,u][0].response is not None
            m=e["models"]
            assert x not in m["support"]
            if e["local_conflict"]:
                assert w is None and pending[a,x,u]["regression"]
                stats[a][wave]["failure_generated_isolation"]+=1
            active[a]=e
        elif kind=="observed":
            p=active.pop(a)
            assert e["ideation"]==p["ideation"]
            q=e["ideation"]
            x,u,w=q["root"],q["first"],q["second"]
            t=op[x].tick
            trial=qrows.pop(a)
            g=stats[a][wave]
            if w is None:
                assert basis[x]["trace"][:t]==trial["trace"][:t]
                f=readfirst(x,op[x],u,basis[x]["result"],trial)
                signals[a,x,u]=f,trial
                v=f
                if (a,x,u) in pending:
                    raw=acted[a,x]
                    prior=pending.pop((a,x,u))
                    late=prior["second"]
                    assert raw["trace"][:t+1]==trial["trace"][:t+1] and raw["trace"][t+1]["at"]["action"]==late
                    pair=Second(x,f.response,late,f.ending,raw["result"])
                    assert e["earlier_pair"]==normalize(asdict(pair))
                    g["real_joined_comparison"]+=1
                    if prior["regression"]:
                        preserved=not bool(prior["original"]&~f.ending)
                        g["for_failure_first_alone_preserves"]+=preserved
                        g["for_failure_first_alone_already_loses"]+=not preserved
                        if len(examples)<15:
                            examples.append(dict(wave=wave,arm=a,cycle=cycle,case=x,ordinary=prior["original"],
                                first_only=f.ending,whole=prior["actual"],query=p,answer=e))
                else:
                    assert e["earlier_pair"] is None
            else:
                f,ref=signals[a,x,u]
                assert ref["trace"][:t+1]==trial["trace"][:t+1] and trial["trace"][t+1]["at"]["action"]==w
                v=Second(x,f.response,w,f.ending,trial["result"])
                assert e["earlier_pair"] is None
            assert e["fact"]==normalize(asdict(v))
            m=p["models"]
            y=v.ending
            g["paid"]+=1
            if m["old"] is None:
                assert e["comparison"] is None
            else:
                r=e["comparison"]
                l0,l1=m["old"][y],m["recent"][y]
                assert r["inherited_probability"]==l0 and r["recent_probability"]==l1 and r["root"]==x
                assert r["key"]==m["key"] and r["x"]==m["x"]
                assert abs(sum(m["old"])-1)<1e-10 and abs(sum(m["recent"])-1)<1e-10
                g["comparative_answers"]+=1
                g["old_logloss"]-=log(l0)
                g["recent_logloss"]-=log(l1)
                g["true_result_favors_old"]+=l0>l1
                g["true_result_favors_recent"]+=l1>l0
                group="hi" if data["worlds"][str(x)]["intake"]>=2 else "lo"
                g["weight_count_"+group]+=1
                g["weight_sum_"+group]+=m["weight"]
            f,after=p["decision_before"],e["decision_after"]
            g["actual_answer_revised_opening"]+=f["action"]!=after["action"]
            g["actual_answer_revised_tail"]+=p["response_before"]!=e["response_after"]
            paid[a]+=1
        elif kind=="programs":
            assert e["actors"]["current"]==installed[a]
            programs=e["actors"]
            assert "draft" in programs
            panels[a,cycle]["definitions"]=programs
        elif kind=="adopt":
            p=e["decision"]
            q=panels[a,cycle]
            assert {k:[e["result"] for e in rows] for k,rows in q.items() if k!="definitions"}==p["profiles"]
            assert {k:sum(len(e["trace"]) for e in rows) for k,rows in q.items() if k!="definitions"}==p["steps"]
            assert e["chosen"]==q["definitions"][p["role"]]
            stats[a][wave]["adopt_"+p["role"]]+=1
            installed[a]=e["chosen"]
    assert not active and not qrows and all(paid[a]==budget for a in c["arms"])
    assert data["final"]==installed
    for (wave,x),v in held.items():
        y,group=v["shared"]
        waves[wave]["anchor_count_"+group]+=1
        waves[wave]["anchor_both_"+group]+=y==3
        for a,g in stats.items():
            z,other=v[a]
            assert group==other
            g[wave]["held_count_"+group]+=1
            g[wave]["held_both_"+group]+=z==3
            g[wave]["held_vs_anchor_"+group+"_"+relation(z,y)]+=1
            for b in c["arms"]:
                g[wave]["held_vs_"+b+"_"+group+"_"+relation(z,v[b][0])]+=1
    return dict(seed=s,index=i,worlds=tape.count,shared=waves,arms=stats,witnesses=examples,totals=data["totals"])


def main():
    out=HERE/"analysis1"
    out.mkdir()
    m=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=m["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/f)==h for f,h in m["inputs"].items())
    src,prior,catalog,_,_=snapshot(c)
    assert src==m["sources"] and prior==m["prior"]
    donors={x:donor_book(catalog,x) for x in {r["ancestor"] for r in prior}}
    jobs=[(c["seed_start"]+i,i,src[r["source"]],r,c,donors[r["ancestor"]]) for i,r in enumerate(prior)]
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{v[0]}.json.gz" for v in jobs}
    total,worlds=Counter(),Counter()
    summary,shared=defaultdict(lambda:defaultdict(Counter)),defaultdict(Counter)
    lives=[]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for r in pool.map(inspect,jobs):
            total.update(r.pop("totals"))
            worlds.update(r["worlds"])
            for a,g in r["arms"].items():
                for v,items in g.items():
                    summary[a][v].update(items)
            for v,items in r["shared"].items():
                shared[v].update(items)
            lives.append(r)
            if len(lives)%30==0:
                print(len(lives),"lifetimes checked",flush=True)
    assert total==end["totals"]
    brief=dict(lives=len(lives),worlds=worlds,shared=shared,arms=summary,totals=total)
    write(out/"summary.json",brief)
    write(out/"per_life.json",lives)
    print(json.dumps(brief,indent=2))


if __name__=="__main__":
    main()
