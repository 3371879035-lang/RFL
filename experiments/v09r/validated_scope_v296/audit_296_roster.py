"""Check new same-backbone questions and the effect of their evidence on complete behavior."""
from collections import Counter, defaultdict, deque
from random import Random
import gzip
import json

from run_296 import HERE,REPO,compile_source,digest,historical,prefix_bits,question_sets,study,write
from rfl_scope_learning import OneTest,Scoped,Scope
from rfl_sequences import Program
from audit_286 import physical,encode
from review import rr


class ReplayStep:
    def __init__(self,tape,row,actor):
        self.row,self.tape,self.r=row,tape,rr(row)
        done=[]
        for v in self.r.trace:
            s=v.at
            shorter=self.r.trace[:s.t]
            if isinstance(actor,(Scoped,OneTest)):
                a=actor.backbone.action(s.t,s.x,s.base,shorter)
                b=a
                if isinstance(actor,Scoped) and not done:
                    b=actor.choice(s.t,s.x,a,shorter)
                if isinstance(actor,OneTest) and (s.t,a)==(actor.key.t,actor.key.was):
                    b=actor.key.try_
                if a!=b:
                    done.append((s.t,a,b))
            elif isinstance(actor,Program):
                b=actor.action(s.t,s.x,s.base,shorter)
            else:
                b=actor.action(s.t,s.x,s.base)
            assert s.action==b
        tape.moves[id(row)]=tuple(done)

    def finish(self):
        assert self.tape.todo.popleft() is self.row
        return self.r


class Tape:
    def __init__(self,record):
        self.worlds=record["worlds"]
        self.todo=deque(r for r in record["events"] if r["kind"]=="run")
        self.by_case=defaultdict(deque)
        self.moves={}
        for r in self.todo:
            self.by_case[r["case"]].append(r)

    def allocate(self,offset,n,zone):
        x=tuple(range(offset,offset+n))
        assert all(str(i) in self.worlds for i in x)
        return x

    def session(self,root,actor,override=None):
        assert override is None
        return ReplayStep(self,self.by_case[root].popleft(),actor)


def relation(new,reference):
    if reference&~new:
        return "trade" if new&~reference else "loss"
    return "gain" if new!=reference else "same"


def compare(new,source,base,tape,counters):
    p=tape.moves[id(new)]
    q=tape.moves[id(source)]
    result=relation(new["result"],source["result"])
    counters[result]+=1
    assert len(p)<=1 and len(q)<=1
    if p==q:
        assert new["trace"]==source["trace"] and result=="same"
        return
    t=min(z[0] for z in (*p,*q))
    assert new["trace"][:t]==source["trace"][:t]==base["trace"][:t]
    assert new["trace"][t]["at"]["action"]!=source["trace"][t]["at"]["action"]
    state="replace" if p and q else "enable" if p else "suppress"
    if not p:
        assert new["trace"]==base["trace"]
    if not q:
        assert source["trace"]==base["trace"]
    counters["changed"]+=1
    counters[state+"_"+result]+=1
    counters[state]+=1


def verify(z,c,s):
    tape=Tape(z)
    after=study(tape,z["seed"],z["source"],s,c)
    assert encode(after)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.todo and all(not q for q in tape.by_case.values())
    _,basis,_,old=compile_source(s,c["neighbors"])
    eligible={(o.context.key.t,o.context.key.was,o.context.key.try_) for o in old if o.valid_source}
    sources={(o.root,o.context.key) for o in old}
    slots=None
    groups={a:Counter() for a in c["arms"]}
    whole_stats={a:Counter() for a in groups}
    held_stats={a:Counter() for a in groups}
    shared=Counter()
    store, pending, replies = {},{},defaultdict(dict)
    programs,boards={},defaultdict(lambda: defaultdict(list))
    held=defaultdict(dict)
    live_examples=[]
    for e in z["events"]:
        k,a,x=e["kind"],e.get("arm","shared"),e.get("case")
        if k=="run":
            physical(e,z["worlds"][str(x)])
            r=e["role"]
            assert (a,r,x) not in store
            store[a,r,x]=e
            if not r.startswith("held"):
                for s_ in (groups.values() if a=="shared" else (groups[a],)):
                    s_["step_cost"]+=len(e["trace"])
                    if r.startswith("ordinary_"):
                        for b in c["step_landmarks"]:
                            s_[f"success_within_{b}"]+=s_["step_cost"]<=b and e["result"]==3
            if r.startswith(("whole_","recheck_")):
                phase,role=r.split("_",1)
                boards[a,phase][role].append(e)
            if r=="ordinary_after":
                groups[a]["ordinary_after_complete"]+=e["result"]==3
                groups[a]["ordinary_after_edits"]+=bool(tape.moves[id(e)])
            if r.startswith("held_"):
                held[x][a,r]=e
        elif k=="allocation":
            assert slots is None
            slots=e
            shared["slots"]+=e["count"]
            # Native saved the roster objects by reference; the written lists are
            # their survivors. Independently reconstruct what was available BEFORE asks.
            frames={root:r for (arm,role,root),r in store.items() if role=="ordinary_basis"}
            order=list(frames)
            Random(z["seed"]*7669).shuffle(order)
            keys=Scope(old,(),c["neighbors"]).keys()
            domains={i:question_sets(basis,frames[i],keys) for i in order}
            roster={a:[i for i in order if domains[i][1 if a=="search_more" else 0]] for a in c["arms"]}
            assert e["frames"]==len(frames)
            assert e["count"]==min(c["extra_max"],*(len(v) for v in roster.values()))
            shared["source_scope_roots"]+=len(roster["transfer_feedback"])
        elif k=="question":
            assert slots is not None
            cx=e["context"]
            p=cx["key"]
            t,inc,to=p["t"],p["was"],p["try_"]
            selected=(t,inc,to)
            original=store["shared","ordinary_basis",x]
            site=original["trace"][t]["at"]
            assert cx["x"]==site["x"] and inc==site["action"] and to!=inc
            assert cx["lineage"]==list(prefix_bits(basis,original,t))
            assert (selected in eligible)==(a!="search_more")
            assert a!="search_more" or original["result"]!=3
            assert e["positions"]==roster[a][:c["window_roots"]]
            assert x in e["positions"] and x not in replies[a]
            roster[a].remove(x)
            book=e["before"]
            assert all(any(r==q and (b.t,b.was,b.try_)==selected for r,b in sources) for q in book["from_roots"])
            assert all((i in replies[a] and replies[a][i]["fact"]["context"]["key"]==p) for i in book["to_roots"])
            assert all(y>=1/3 for y in book["mass"])
            assert sum(book["mass"])<=2+len(book["to_roots"])+1e-11
            changed=e["without_directing"]!=dict(case=x,context=cx)
            assert a!="transfer_uniform" or not changed
            groups[a]["directing_changed_question"]+=changed
            groups[a]["questions_on_completed_reference"]+=original["result"]==3
            groups[a]["question_lineage_unseen"]+=not any(
                (r.context.key.t,r.context.key.was,r.context.key.try_)==selected and list(r.context.lineage)==cx["lineage"]
                for r in old if r.valid_source)
            pending[a,x]=e
        elif k=="feedback":
            assert (a,x) in pending
            f=e["fact"]
            previous=store["shared","ordinary_basis",x]
            raw=store[a,"paired_test",x]
            q=pending[a,x]["context"]
            t=q["key"]["t"]
            assert raw["trace"][:t]==previous["trace"][:t]
            assert raw["trace"][t]["at"]["x"]==q["x"]
            assert tape.moves[id(raw)]==((t,q["key"]["was"],q["key"]["try_"]),)
            assert f["context"]==q and f["nominal"]==previous["result"] and f["actual"]==raw["result"]
            result=relation(f["actual"],f["nominal"])
            assert e["effect"]==dict(gain=1,same=0,loss=-1,trade=-1)[result]
            groups[a]["paired_"+result]+=1
            replies[a][x]=e
        elif k=="programs":
            assert set(e["roles"])<={"current","basis","original","source_scope","learned","prior"}
            programs[a,e["phase"]]=e["roles"]
        elif k=="selection":
            phase,d=e["phase"],e["choice"]
            board=boards[a,phase]
            assert d["profiles"]=={k:[r["result"] for r in w] for k,w in board.items()}
            assert d["steps"]=={k:sum(len(r["trace"]) for r in w) for k,w in board.items()}
            assert len({tuple(r["case"] for r in w) for w in board.values()})==1
            now=d["profiles"]["current"]
            accept={k for k,v in d["profiles"].items() if now!=v and all(p&q==q for p,q in zip(v,now,strict=True))}
            assert accept==set(d["admissible"])
            role=d["role"]
            assert (not accept and role=="current") or role in accept
            groups[a][phase+"_picked_"+role]+=1
            if phase=="whole" and "learned" in board:
                for u,v,b in zip(board["learned"],board["source_scope"],board["basis"],strict=True):
                    assert u["case"]==v["case"]==b["case"] and ("shared","ordinary_basis",u["case"]) not in store
                    compare(u,v,b,tape,whole_stats[a])
                if role=="learned":
                    live_examples.append(dict(arm=a,choice=d,case=[r["case"] for r in board["learned"]],
                                             actual_edits=[tape.moves[id(r)] for r in board["learned"]]))

    assert roster==slots["available"] # independently reproduced survivors
    assert all(len(replies[a])==slots["count"] for a in groups)
    assert len(held)==len(c["zones"])*c["held_each"]
    for x,records in held.items():
        before=records["shared","held_source_scope"]
        b=records["shared","held_basis"]
        a0=records["shared","held_prior"]
        p0=records["shared","held_original"]
        for tag,r in (("base",b),("historical",a0),("old_candidate",p0),("source_scope",before)):
            shared[tag+"_both"]+=r["result"]==3
        for a,g in groups.items():
            p=records[a,"held_proposal"]
            live=records[a,"held_live"]
            compare(p,before,b,tape,held_stats[a])
            g["held_candidate_both"]+=p["result"]==3
            g["held_live_both"]+=live["result"]==3
            g["held_live_edits"]+=bool(tape.moves[id(live)])
            g["held_live_vs_prior_"+relation(live["result"],a0["result"])]+=1
            g["held_live_vs_search_"+relation(live["result"],records["search_more","held_live"]["result"])]+=1
            g["held_candidate_vs_scope_"+relation(p["result"],before["result"])]+=1
            if len(live_examples)<8 and tape.moves[id(p)]!=tape.moves[id(before)]:
                v=relation(p["result"],before["result"])
                if v!="same":
                    live_examples.append(dict(arm=a,case=x,old_scope_result=before["result"],
                                              new_scope_result=p["result"],basis_result=b["result"],
                                              old_edit=tape.moves[id(before)],edit=tape.moves[id(p)]))
    for a,t in groups.items():
        q=z["final"][a]
        t["final_learned_scope"]+=q["kind"]=="scoped" and bool(q["destination"])
    return dict(seed=z["seed"],source=z["source"],shared=shared,arms=groups,
                whole=whole_stats,held=held_stats,examples=live_examples)


def main():
    out=HERE/"analysis3"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=start["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    src,_,_=historical(c)
    assert encode(src)==start["sources"]
    seeds=range(c["seed_start"],c["seed_start"]+c["repeats"]*len(src))
    directory=HERE/"run1/data"
    assert {q.name for q in directory.iterdir()}=={f"{i}.json.gz" for i in seeds}
    counts,common,rows=Counter(),Counter(),[]
    aggregate={tag:{a:Counter() for a in c["arms"]} for tag in ("arms","held","whole")}
    for j,i in enumerate(seeds):
        with gzip.open(directory/f"{i}.json.gz","rt",encoding="utf8") as file:
            raw=json.load(file)
        assert (raw["seed"],raw["source"])==(i,j//c["repeats"])
        r=verify(raw,c,src[raw["source"]])
        rows.append(r)
        counts.update(raw["totals"])
        common.update(r["shared"])
        for k,g in aggregate.items():
            for a,s in r[k].items():
                g[a].update(s)
    assert counts==end["totals"]
    write(out/"summary.json",dict(shared=common,**aggregate,seeds=rows))
    print(json.dumps(dict(shared=common,**aggregate),indent=2))


if __name__=="__main__":
    main()
