"""Verify real questions and compare the next-decision reads against returned facts."""
from collections import Counter,defaultdict
from dataclasses import asdict
import gzip
import json

from run_298 import HERE,REPO,capture,compile_source,digest,historical,prefix_bits,study,write
from rfl_inquiry import legal_feedback,requested
from rfl_scope_learning import Context,EditKey,Fact,Scope
from audit_296 import Tape,compare,physical,encode,relation


def chosen(scope,trace):
    keys=scope.keys()
    for s in trace:
        option=((scope.consult(s.at(k)).mean,k) for k in keys if (k.t,k.was)==(s.t,s.was))
        value,key=max(option,default=(0.,None))
        if value>0:
            return key
    return None


def fact_from(x):
    c=x["context"]
    q=Context(EditKey(**c["key"]),tuple(c["x"]),tuple(c["lineage"]))
    return Fact(x["root"],q,x["nominal"],x["actual"],x["valid_source"])


def inspect(z,c,source):
    tape=Tape(z)
    replay=study(tape,z["seed"],z["source"],source,c)
    assert encode(replay)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.todo and all(not w for w in tape.by_case.values())
    _,b,_,origin=compile_source(source,c["neighbors"])
    keys=Scope(origin,(),c["neighbors"]).keys()
    source_roots={r.root for r in origin}
    arms=c["arms"]
    active={a:Counter() for a in arms}
    effects={a:Counter() for a in arms}
    paid={a:[] for a in arms}
    old_keys={a:set(keys) for a in arms}
    common=Counter()
    raw,questions,ordinary,looked,held={},{},{},{},defaultdict(dict)
    boards=defaultdict(lambda:defaultdict(list))
    actual_examples=[]
    allocation=None
    for e in z["events"]:
        k,a,x=e["kind"],e.get("arm","shared"),e.get("case")
        if k=="run":
            physical(e,z["worlds"][str(x)])
            r=e["role"]
            assert (a,r,x) not in raw
            raw[a,r,x]=e
            if not r.startswith("held"):
                for t in (active.values() if a=="shared" else (active[a],)):
                    t["learning_steps"]+=len(e["trace"])
                    if r.startswith("ordinary"):
                        for s in c["step_landmarks"]:
                            t[f"ordinary_both_by_{s}"]+=t["learning_steps"]<=s and e["result"]==3
            if r=="ordinary_basis":
                ordinary[x]=e
            elif r=="ordinary_footprint":
                looked[x]=capture(b,e)
            elif r=="ordinary_after":
                active[a]["post_complete"]+=e["result"]==3
                active[a]["post_scoped"]+=bool(tape.moves[id(e)])
            elif r.startswith(("whole_","recheck_")):
                phase,name=r.split("_",1)
                boards[a,phase][name].append(e)
            elif r.startswith("held"):
                held[x][a,r]=e
        elif k=="budget":
            allocation=e
            assert set(ordinary).isdisjoint(looked)
            assert tuple(looked)==tuple(e["footprint"])
            assert set(e["roots"])<=set(ordinary)
            common["slots"]+=e["count"]
            common["footprint_roots"]+=len(looked)
        elif k=="inquiry":
            p=e["read"]
            q=e["context"]
            m=EditKey(**q["key"])
            prior=ordinary[x]
            v=prior["trace"][m.t]["at"]
            assert v["x"]==q["x"] and m.was==v["action"] and m.try_!=m.was
            assert list(prefix_bits(b,prior,m.t))==q["lineage"] and prior["result"]==e["nominal"]
            assert e["slot"]==len(paid[a]) and (a,x) not in questions and x in allocation["roots"]
            assert (e["family"]=="validate")== (m in old_keys[a]) and (e["family"]=="validate" or e["nominal"]!=3)
            assert set(p["from_roots"])<=source_roots and set(p["to_roots"])<={f.root for f in paid[a]}
            assert x in p["roots_by_family"][e["family"]]
            wanted=requested("alternating" if a=="alternating" else "adaptive",z["seed"],e["slot"],allocation["count"])
            assert wanted==p["requested"]
            assert not wanted or not p["roots_by_family"][wanted] or wanted==e["family"]
            g=active[a]
            g["inquiry_"+e["family"]]+=1
            g["verified_own_discovery"]+=e["family"]=="validate" and m not in keys
            g["both_classes_offered"]+=all(p["roots_by_family"].values())
            blank=(not p["from_roots"] and not p["to_roots"] and p["backup_mean"]==0 and e["nominal"]==0)
            g["seeks_blank_at_quarter"]+=e["family"]=="seek" and blank
            if a=="reuse":
                for pr in (p["projected"],p["local_projection"]):
                    assert set(pr["could_change"])<=set(looked) and pr["matched"]>=len(pr["could_change"])
                    assert 0<=pr["switch"]<=1+1e-12 and pr["impact"]>=0
                assert p["projected"]["impact"]>=p["local_projection"]["impact"]
                other=p["local_context"]
                assert p["local_case"] in p["roots_by_family"][p["local_family"]]
                w=ordinary[p["local_case"]]["trace"][other["key"]["t"]]["at"]
                assert (w["x"],w["action"])==(other["x"],other["key"]["was"])
                differ=(x,q)!=(p["local_case"],other)
                g["different_from_same_information_local"]+=differ
                g["different_use_from_same_information_local"]+=e["family"]!=p["local_family"]
                g["strict_impact_advantage_of_selected"]+=p["projected"]["impact"]>p["local_projection"]["impact"]
                g["expected_changed_footprint_decisions"]+=p["projected"]["switch"]*len(looked)
            questions[a,x]=e
        elif k=="actual":
            q=questions[a,x]
            f=fact_from(e["evidence"])
            t=f.context.key.t
            r=raw[a,"paired_test",x]
            p=ordinary[x]
            assert p["trace"][:t]==r["trace"][:t]
            assert f.nominal==p["result"] and f.actual==r["result"] and f.state==e["sign"]
            assert e["sign"] in legal_feedback(f.nominal)
            assert tape.moves[id(r)]==((t,f.context.key.was,f.context.key.try_),)
            result=relation(f.actual,f.nominal)
            g=active[a]
            g[e["family"]+"_"+result]+=1
            if a=="reuse":
                pre=Scope(origin,tuple(paid[a]),c["neighbors"])
                post=Scope(origin,(*paid[a],f),c["neighbors"])
                still={}
                for case,seq in looked.items():
                    u,v=chosen(pre,seq),chosen(post,seq)
                    if u!=v:
                        still[case]=[asdict(u) if u else None,asdict(v) if v else None]
                pred=q["read"]["projected"]["could_change"]
                assert set(still)<=set(pred)
                g["fact_really_changes_a_reused_decision"]+=bool(still)
                g["changed_footprint_decisions_after_fact"]+=len(still)
                g["more_footprint_edits"]+=sum(u is None for u,v in still.values())
                g["fewer_footprint_edits"]+=sum(v is None for u,v in still.values())
                if still and len(actual_examples)<4 and (x,q["context"])!=(q["read"]["local_case"],q["read"]["local_context"]):
                    actual_examples.append(dict(question=q,reply=e,addresses=still))
            paid[a].append(f)
            if e["sign"]==1:
                old_keys[a].add(f.context.key)
        elif k=="selection":
            d=e["choice"]
            tag=e["phase"]
            choices=boards[a,tag]
            assert d["profiles"]=={k:[q["result"] for q in s] for k,s in choices.items()}
            assert d["steps"]=={k:sum(len(q["trace"]) for q in s) for k,s in choices.items()}
            assert len({tuple(q["case"] for q in s) for s in choices.values()})==1
            now=d["profiles"]["current"]
            passed={k for k,y in d["profiles"].items() if y!=now and all(n&p==p for n,p in zip(y,now,strict=True))}
            assert passed==set(d["admissible"])
            assert (not passed and d["role"]=="current") or d["role"] in passed
            active[a][tag+"_"+d["role"]]+=1
    assert len(looked)==len(c["zones"])*c["footprint_each"]
    assert len(ordinary)==len(c["zones"])*c["question_each"]
    assert all(len(s)==allocation["count"] for s in paid.values())
    assert len(held)==len(c["zones"])*c["held_each"]
    assert set(held).isdisjoint(looked) and set(held).isdisjoint(ordinary)
    for case,r in held.items():
        b=r["shared","held_basis"]
        p=r["shared","held_prior"]
        s=r["shared","held_source_scope"]
        common["anchor_held_both"]+=p["result"]==3
        common["basis_held_both"]+=b["result"]==3
        common["source_scope_held_both"]+=s["result"]==3
        for a,g in active.items():
            live=r[a,"held_live"]
            draft=r[a,"held_proposal"]
            compare(draft,s,b,tape,effects[a])
            g["held_proposal_both"]+=draft["result"]==3
            g["held_live_both"]+=live["result"]==3
            g["held_live_scoped"]+=bool(tape.moves[id(live)])
            g["live_vs_local_"+relation(live["result"],r["local","held_live"]["result"])]+=1
            g["live_vs_alternating_"+relation(live["result"],r["alternating","held_live"]["result"])]+=1
    for a,g in active.items():
        r=z["final"][a]
        g["settled_scoped_with_new_facts"]+=r["kind"]=="scoped" and bool(r["destination"])
    return dict(seed=z["seed"],source=z["source"],common=common,arms=active,held=effects,examples=actual_examples)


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
    seeds=range(c["seed_start"],c["seed_start"]+len(src)*c["repeats"])
    data=HERE/"run1/data"
    assert {p.name for p in data.iterdir()}=={f"{s}.json.gz" for s in seeds}
    total,shared,rows=Counter(),Counter(),[]
    modes={kind:{a:Counter() for a in c["arms"]} for kind in ("arms","held")}
    for i,s in enumerate(seeds):
        with gzip.open(data/f"{s}.json.gz","rt",encoding="utf8") as f:
            raw=json.load(f)
        assert (raw["seed"],raw["source"])==(s,i//c["repeats"])
        r=inspect(raw,c,src[raw["source"]])
        total.update(raw["totals"])
        shared.update(r["common"])
        rows.append(r)
        for k,values in modes.items():
            for a,y in r[k].items():
                values[a].update(y)
    assert total==end["totals"]
    write(out/"summary.json",dict(shared=shared,**modes,seeds=rows))
    print(json.dumps(dict(shared=shared,**modes),indent=2))


if __name__=="__main__":
    main()
