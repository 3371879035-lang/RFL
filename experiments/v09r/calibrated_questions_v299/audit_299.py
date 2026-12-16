"""Read actual transitions, pre-answer probabilities and retained program actions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json

from run_299 import HERE, REPO, V298, background, book_excluding, capture, compile_source, digest, study, write
from audit_298 import chosen, fact_from
from audit_296 import Tape, encode, physical, relation
from rfl_query_forecast import MODES
from rfl_scope_learning import Scope


def brier(outcome, probabilities):
    return sum((p-(z==outcome))**2 for z,p in enumerate(probabilities,-1))


def score(g,q,sign,suffix=""):
    g["questions"+suffix]+=1
    g["positive"+suffix]+=sign==1
    g["no_change"+suffix]+=sign==0
    g["loss_or_trade"+suffix]+=sign==-1
    for model,p in q["read"]["forecast"].items():
        assert all(0<=x<=1 for x in p) and abs(sum(p)-1)<1e-12
        assert all(p[z+1]==0. for z in (-1,0,1) if z not in q["read"]["legal"])
        g["brier_"+model+suffix]+=brier(sign,p)
        g["expect_gain_"+model+suffix]+=p[2]
        g["expect_same_"+model+suffix]+=p[1]


def address(q):
    return q["case"],q["context"]


def inspect(job):
    seed,index,source,c,hist=job
    with gzip.open(HERE/"run1/data"/f"{seed}.json.gz","rt",encoding="utf8") as f:
        z=json.load(f)
    assert (z["seed"],z["source"])==(seed,index)
    tape=Tape(z)
    fresh=study(tape,seed,index,source,c,hist)
    assert encode(fresh)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.todo and all(not v for v in tape.by_case.values())
    _,b,_,origin=compile_source(source,c["neighbors"])
    source_keys=Scope(origin,(),c["neighbors"]).keys()
    arms={a:Counter() for a in MODES}
    common=Counter()
    actual,ordinary,shapes,asked={},{},{},{}
    pay={a:[] for a in MODES}
    held=defaultdict(dict)
    candidates={a:[] for a in MODES}
    panels=defaultdict(dict)
    for e in z["events"]:
        k,a,x=e["kind"],e.get("arm","shared"),e.get("case")
        if k=="run":
            physical(e,z["worlds"][str(x)])
            r=e["role"]
            if r.startswith("held"):
                held[x][a,r]=e
            else:
                for g in (arms.values() if a=="shared" else (arms[a],)):
                    g["learning_steps"]+=len(e["trace"])
                    if r.startswith("ordinary"):
                        for n in c["step_landmarks"]:
                            g[f"both_within_{n}"]+=e["result"]==3 and g["learning_steps"]<=n
            if r=="ordinary_basis":
                ordinary[x]=e
            elif r=="ordinary_footprint":
                shapes[x]=capture(b,e)
            elif r=="paired_test":
                assert (a,x) in asked
                actual[a,x]=e
            elif r=="ordinary_after":
                arms[a]["future_both"]+=e["result"]==3
        elif k=="budget":
            budget=e
            assert set(ordinary).isdisjoint(shapes)
            assert tuple(shapes)==tuple(e["footprint"])
            common["inquiry_allowance"]+=e["count"]
        elif k=="inquiry":
            assert e["slot"]==len(pay[a])
            assert e["nominal"]==ordinary[x]["result"] and x in budget["roots"]
            assert (a,x) not in asked and (a,x) not in actual
            p=e["read"]
            assert address(p["shadows"][a])==address(e) and e["family"]==p["shadows"][a]["family"]
            assert x in p["roots_by_family"][e["family"]]
            assert set(p["projected"]["could_change"])<=set(shapes)
            assert set(p["to_roots"])<={f.root for f in pay[a]}
            g=arms[a]
            for model,shadow in p["shadows"].items():
                g["different_from_"+model]+=address(e)!=address(shadow)
                g["different_use_from_"+model]+=e["family"]!=shadow["family"]
            g[e["family"]]+=1
            g["expected_footprint_changes"]+=p["projected"]["switch"]*len(shapes)
            asked[a,x]=e
        elif k=="actual":
            q=asked.pop((a,x))
            v=actual.pop((a,x))
            f=fact_from(e["evidence"])
            old=ordinary[x]
            key=f.context.key
            p=q["read"]
            s=f.state
            assert e["family"]==q["family"] and e["sign"]==s and asdict(key)==q["context"]["key"]
            assert f.nominal==old["result"] and f.actual==v["result"]
            assert tape.moves[id(v)]==((key.t,key.was,key.try_),)
            assert old["trace"][:key.t]==v["trace"][:key.t]
            arm=arms[a]
            score(arm,q,s)
            arm[q["family"]+"_"+relation(f.actual,f.nominal)]+=1
            blank=(q["family"]=="seek" and not p["from_roots"] and not p["to_roots"]
                   and q["nominal"]==0 and p["backup_mean"]==0.)
            if blank:
                score(arm,q,s,"_blank")
            pre=Scope(origin,tuple(pay[a]),c["neighbors"])
            post=Scope(origin,(*pay[a],f),c["neighbors"])
            assert (q["family"]=="validate")== (key in pre.keys())
            if q["family"]=="validate" and key not in source_keys:
                arm["retested_own_discovery"]+=1
            reads=[]
            for r,sites in shapes.items():
                u,w=chosen(pre,sites),chosen(post,sites)
                if u!=w:
                    reads.append(dict(case=r,previous=asdict(u) if u else None,updated=asdict(w) if w else None))
            assert {r["case"] for r in reads}<=set(p["projected"]["could_change"])
            arm["facts_change_read"]+=bool(reads)
            arm["changed_reads"]+=len(reads)
            pay[a].append(f)
            compare="history" if a=="online" else "flat"
            if a!="flat" and reads and s==1 and key not in pre.keys() and address(q)!=address(p["shadows"][compare]):
                candidates[a].append((key,dict(question=q,actual=e,baseline_bits=f.nominal,new_bits=f.actual,reads=reads)))
        elif k=="selection":
            phase,p=e["phase"],e["choice"]
            panels[a][phase]=p
            arms[a][phase+"_"+p["role"]]+=1
            base=p["profiles"]["current"]
            valid={j for j,y in p["profiles"].items() if y!=base and all(u&v==v for u,v in zip(y,base,strict=True))}
            assert valid==set(p["admissible"])
            assert (not valid and p["role"]=="current") or p["role"] in valid
    assert not actual and not asked
    assert all(len(v)==budget["count"] for v in pay.values())
    assert len(held)==len(c["zones"])*c["held_each"]
    assert not set(held)&(set(ordinary)|set(shapes))
    examples=[]
    for x,entries in held.items():
        y=entries["shared","held_basis"]["result"]
        common["basis_held_both"]+=y==3
        for a,g in arms.items():
            r=entries[a,"held_live"]
            draft=entries[a,"held_proposal"]
            g["held_live_both"]+=r["result"]==3
            g["held_proposal_both"]+=draft["result"]==3
            g["held_vs_basis_"+relation(r["result"],y)]+=1
            g["held_vs_flat_"+relation(r["result"],entries["flat","held_live"]["result"])]+=1
            g["held_vs_history_"+relation(r["result"],entries["history","held_live"]["result"])]+=1
            g["held_actual_edit"]+=bool(tape.moves[id(r)])
            for key,w in candidates[a]:
                first=(key.t,key.was,key.try_)
                if (z["final"][a]["kind"]=="scoped" and relation(r["result"],y)=="gain"
                        and tape.moves[id(r)]==(first,)):
                    g["gain_on_held_from_newly_tested_key"]+=1
                    if not any(ex["arm"]==a for ex in examples):
                        examples.append(dict(arm=a,**w,whole=panels[a]["whole"],recheck=panels[a]["recheck"],
                                             held_case=x,held_before=y,held_after=r["result"]))
    for a,g in arms.items():
        desc=z["final"][a]
        g["settled_new_program"]+=desc["kind"]=="scoped" and bool(desc["destination"])
    return dict(seed=seed,source=index,common=common,arms=arms,examples=examples,totals=z["totals"])


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=start["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    src=start["sources"]
    background_rows,_=background(src,c)
    assert background_rows==start["background"]
    histories={x:book_excluding(background_rows,x) for x in {s["history"]["seed"] for s in src}}
    seeds=range(c["seed_start"],c["seed_start"]+len(src)*c["repeats"])
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{s}.json.gz" for s in seeds}
    total,shared,rows=Counter(),Counter(),[]
    modes={a:Counter() for a in MODES}
    jobs=[(s,i//c["repeats"],src[i//c["repeats"]],c,histories[src[i//c["repeats"]]["history"]["seed"]])
          for i,s in enumerate(seeds)]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for row in pool.map(inspect,jobs,chunksize=1):
            total.update(row.pop("totals"))
            shared.update(row["common"])
            rows.append(row)
            for a,g in row["arms"].items():
                modes[a].update(g)
            if len(rows)%30==0:
                print(len(rows),"read and reconciled",flush=True)
    assert total==end["totals"]
    summary=dict(shared=shared,arms=modes,totals=total,raw_lives=len(rows),background_count=len(background_rows),
                 background_by_class=dict(Counter(f'{r["nominal"]}/{r["family"]}/{r["sign"]}' for r in background_rows)))
    write(out/"summary.json",summary)
    write(out/"per_life.json",rows)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
