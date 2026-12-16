"""Check fresh inquiry, actual feedback causality and whole-program usage without physics reruns."""
from collections import Counter,defaultdict
import gzip
import json

from run_297 import HERE,REPO,compile_source,digest,historical,prefix_bits,study,write
from rfl_inquiry import legal_feedback,requested
from audit_296 import Tape,compare,physical,encode,relation


def inspect(raw,c,source):
    tape=Tape(raw)
    again=study(tape,raw["seed"],raw["source"],source,c)
    assert encode(again)=={k:v for k,v in raw.items() if k!="worlds"}
    assert not tape.todo and all(not q for q in tape.by_case.values())
    _,basis,_,orig=compile_source(source,c["neighbors"])
    arms=c["arms"]
    from_source={x.root:x for x in orig}
    supported={tuple((f.context.key.t,f.context.key.was,f.context.key.try_))
               for f in orig if f.valid_source}
    fact={a:{} for a in arms}
    notes={a:[] for a in arms}
    choices={a:{} for a in arms}
    observations={a:Counter() for a in arms}
    held_effects={a:Counter() for a in arms}
    common=Counter()
    seen,reference,panels,whole_examples={}, {},defaultdict(lambda:defaultdict(list)),[]
    held,pending=defaultdict(dict),{}
    evidence_examples=[]
    plan=None
    for e in raw["events"]:
        kind,r,a=e["kind"],e.get("case"),e.get("arm","shared")
        if kind=="run":
            role=e["role"]
            physical(e,raw["worlds"][str(r)])
            assert (a,role,r) not in seen
            seen[a,role,r]=e
            if not role.startswith("held"):
                for d in (observations.values() if a=="shared" else (observations[a],)):
                    d["learning_steps"]+=len(e["trace"])
                    if role.startswith("ordinary_"):
                        for mark in c["step_landmarks"]:
                            d[f"complete_within_{mark}"]+=d["learning_steps"]<=mark and e["result"]==3
            if role=="ordinary_basis":
                reference[r]=e
            if role=="ordinary_after":
                d=observations[a]
                d["later_both"]+=e["result"]==3
                d["later_scoped_edits"]+=bool(tape.moves[id(e)])
            elif role.startswith(("whole_","recheck_")):
                phase,which=role.split("_",1)
                panels[a,phase][which].append(e)
            elif role.startswith("held"):
                assert r not in reference
                held[r][a,role]=e
        elif kind=="budget":
            plan=e
            common["size"]+=e["count"]
        elif kind=="inquiry":
            p=e["context"]
            v=p["key"]
            key=(v["t"],v["was"],v["try_"])
            t=v["t"]
            k=e["family"]
            b=reference[r]
            view=b["trace"][t]["at"]
            assert (view["action"],view["x"])==(v["was"],p["x"]) and v["try_"]!=v["was"]
            assert p["lineage"]==list(prefix_bits(basis,b,t))
            assert (r in plan["roots"] and r not in fact[a] and e["slot"]==len(notes[a]) and e["nominal"]==b["result"])
            book=e["read"]
            live=choices[a]
            had=key in supported or key in live
            assert (k=="validate")==had
            assert k!="seek" or b["result"]!=3
            wanted=requested(a,raw["seed"],e["slot"],plan["count"])
            assert book["requested"]==wanted
            assert r in book["roots_by_family"][k]
            assert wanted is None or not book["roots_by_family"][wanted] or wanted==k
            assert all(i in from_source for i in book["from_roots"])
            assert all(i in fact[a] and fact[a][i]["evidence"]["context"]["key"]==v for i in book["to_roots"])
            z=observations[a]
            z[k]+=1
            z["both_families_available"]+=all(book["roots_by_family"].values())
            z["requested_but_unavailable"]+=wanted is not None and k!=wanted
            if k=="validate" and key not in supported:
                assert live[key]["sign"]==1
                z["validate_new_discovery"]+=1
            prev=e["without_recent"]
            if prev is not None:
                assert a=="adaptive" and notes[a]
                f=notes[a][-1]
                assert prev["removed"]==f["case"] and prev["sign"]==f["sign"]
                changed=(prev["case"],prev["context"])!=(r,p)
                family_shift=prev["family"]!=k
                z["recent_changes_actual_question"]+=changed
                z["recent_changes_purpose"]+=family_shift
                z["family_change_same_question"]+=family_shift and not changed
                z["recent_changes_question_after_negative"]+=changed and prev["sign"]==-1
                switched=prev["family"]=="validate" and k=="seek" and prev["sign"]==-1
                z["negative_switches_to_seek"]+=switched
                if family_shift and (switched or len(evidence_examples)<2):
                    evidence_examples.append(dict(before=prev,after=e,last_outcome=f,physical_question_diff=changed))
            elif a=="adaptive":
                assert not notes[a]
            pending[a,r]=e
        elif kind=="actual":
            q=pending[a,r]
            f=e["evidence"]
            v=f["context"]["key"]
            t=v["t"]
            b=reference[r]
            result=seen[a,"paired_test",r]
            assert f["context"]==q["context"] and f["nominal"]==b["result"] and f["actual"]==result["result"]
            assert b["trace"][:t]==result["trace"][:t] and result["trace"][t]["at"]["x"]==f["context"]["x"]
            assert tape.moves[id(result)]==((t,v["was"],v["try_"]),)
            d=relation(f["actual"],f["nominal"])
            assert e["sign"]==dict(gain=1,same=0,loss=-1,trade=-1)[d] and e["sign"] in legal_feedback(f["nominal"])
            k=e["family"]
            observations[a][k+"_"+d]+=1
            if k=="seek" and d=="gain":
                choices[a][v["t"],v["was"],v["try_"]]=e
            fact[a][r]=e
            notes[a].append(e)
        elif kind=="selection":
            phase,rec=e["phase"],e["choice"]
            p=panels[a,phase]
            assert rec["profiles"]=={k:[x["result"] for x in v] for k,v in p.items()}
            assert rec["steps"]=={k:sum(len(r["trace"]) for r in v) for k,v in p.items()}
            assert len({tuple(r["case"] for r in v) for v in p.values()})==1
            present=rec["profiles"]["current"]
            accepted={k for k,y in rec["profiles"].items()
                      if y!=present and all(v&x==x for v,x in zip(y,present,strict=True))}
            assert set(rec["admissible"])==accepted
            role=rec["role"]
            assert (not accepted and role=="current") or role in accepted
            observations[a][phase+"_picked_"+role]+=1
            if phase=="whole" and role=="learned":
                whole_examples.append(dict(arm=a,chosen=rec,actual_edits=[tape.moves[id(v)] for v in p[role]]))
    assert all(len(fact[a])==plan["count"] for a in arms)
    assert len(held)==len(c["zones"])*c["held_each"]
    for r,b in held.items():
        src=b["shared","held_source_scope"]
        base=b["shared","held_basis"]
        old=b["shared","held_prior"]
        common["held_source_both"]+=src["result"]==3
        common["held_basis_both"]+=base["result"]==3
        common["held_prior_both"]+=old["result"]==3
        for a,z in observations.items():
            p=b[a,"held_proposal"]
            live=b[a,"held_live"]
            compare(p,src,base,tape,held_effects[a])
            z["held_candidate_both"]+=p["result"]==3
            z["held_live_both"]+=live["result"]==3
            z["held_live_scoped_edits"]+=bool(tape.moves[id(live)])
            z["live_vs_alternating_"+relation(live["result"],b["alternating","held_live"]["result"])]+=1
            z["live_vs_blocked_"+relation(live["result"],b["blocked","held_live"]["result"])]+=1
    for a,z in observations.items():
        f=raw["final"][a]
        z["finally_holds_learned"]+=f["kind"]=="scoped" and bool(f["destination"])
    return dict(seed=raw["seed"],source=raw["source"],shared=common,arms=observations,held=held_effects,
                examples=evidence_examples,actual_adoptions=whole_examples)


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=start["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    src,_,_=historical(c)
    assert encode(src)==start["sources"]
    seeds=range(c["seed_start"],c["seed_start"]+c["repeats"]*len(src))
    data=HERE/"run1/data"
    assert {p.name for p in data.iterdir()}=={f"{s}.json.gz" for s in seeds}
    stats,total,rows=Counter(),Counter(),[]
    arms={k:{a:Counter() for a in c["arms"]} for k in ("arms","held")}
    for i,seed in enumerate(seeds):
        with gzip.open(data/f"{seed}.json.gz","rt",encoding="utf8") as f:
            x=json.load(f)
        assert (x["seed"],x["source"])==(seed,i//c["repeats"])
        y=inspect(x,c,src[x["source"]])
        total.update(x["totals"])
        stats.update(y["shared"])
        rows.append(y)
        for k,group in arms.items():
            for a,p in y[k].items():
                group[a].update(p)
    assert total==end["totals"]
    write(out/"summary.json",dict(shared=stats,**arms,seeds=rows))
    print(json.dumps(dict(shared=stats,**arms),indent=2))


if __name__=="__main__":
    main()
