"""Verify that a returned failure changed where, and what, was actually tried."""
from collections import Counter, defaultdict, deque
import gzip
import json

from run_295 import HERE,REPO,digest,historical,restore,study,write
from rfl_reposition import Mended,Intervention
from rfl_sequences import Program
from audit_286 import physical,encode
from review import rr


class View:
    def __init__(self,tape,entry,program):
        self.tape,self.entry,self.r=tape,entry,rr(entry)
        taken=[]
        for i,s in enumerate(self.r.trace):
            v=s.at
            prior=self.r.trace[:i]
            if isinstance(program,(Mended,Intervention)):
                a=program.backbone.action(v.t,v.x,v.base,prior)
                b=a
                if isinstance(program,Intervention):
                    if v.t==program.where.tick and a==program.where.incumbent:
                        b=program.new_action
                elif not taken:
                    candidates=program.alternatives(v.t,v.x,a)
                    if candidates:
                        next_=max(candidates,key=candidates.__getitem__)
                        if candidates[next_]>0:
                            b=next_
                if b!=a:
                    taken.append((v.t,a,b))
            elif isinstance(program,Program):
                b=program.action(v.t,v.x,v.base,prior)
            else:
                b=program.action(v.t,v.x,v.base)
            assert v.action==b
        tape.patch[id(entry)]=tuple(taken)

    def finish(self):
        assert self.tape.queue.popleft() is self.entry
        return self.r


class Tape:
    def __init__(self,z):
        self.worlds=z["worlds"]
        self.queue=deque(r for r in z["events"] if r["kind"]=="run")
        self.by_case=defaultdict(deque)
        self.patch={}
        for r in self.queue:
            self.by_case[r["case"]].append(r)

    def allocate(self,offset,n,zone):
        out=tuple(range(offset,offset+n))
        assert all(str(r) in self.worlds for r in out)
        return out

    def session(self,root,policy,override=None):
        assert override is None
        return View(self,self.by_case[root].popleft(),policy)


def outcome(new,prior):
    if prior&~new:
        return "trade" if new&~prior else "loss"
    return "gain" if new!=prior else "same"


def missing_at(run,bit):
    key="missed" if bit==1 else "damaged"
    return next((t for t,s in enumerate(run["trace"]) if s[key]),len(run["trace"])-1)


def inspect(data,contract,source):
    tape=Tape(data)
    back=study(tape,data["seed"],data["history"],source,contract)
    assert encode(back)=={k:v for k,v in data.items() if k!="worlds"}
    assert not tape.queue and all(not q for q in tape.by_case.values())
    _,old=restore(source,contract["neighbors"])
    first,last=old.moves
    t0,t1=first.tick,last.tick
    arms={a:Counter() for a in contract["arms"]}
    stats=Counter()
    stored,contexts,questions,ordered={},{},{},defaultdict(dict)
    proposed,panels={},{}

    reviews,held=defaultdict(lambda: defaultdict(list)),defaultdict(dict)
    kept=[]
    witnesses=[]
    for e in data["events"]:
        a,x,k=e.get("arm","shared"),e.get("case"),e["kind"]
        if k=="run":
            physical(e,data["worlds"][str(x)])
            r=e["role"]
            assert (a,r,x) not in stored
            stored[a,r,x]=e
            if not r.startswith("held"):
                for s in (arms.values() if a=="shared" else (arms[a],)):
                    s["learning_steps"]+=len(e["trace"])
                    if r.startswith("ordinary_"):
                        for mark in contract["step_landmarks"]:
                            s[f"ordinary_complete_before_{mark}"]+=s["learning_steps"]<=mark and e["result"]==3
            if r.startswith(("whole_","recheck_")):
                tag,role=r.split("_",1)
                reviews[a,tag][role].append(e)
            if r=="ordinary_after":
                u=arms[a]
                u["future_complete"]+=e["result"]==3
                u["future_new_acts"]+=bool(tape.patch[id(e)])
                u["future_relocated"]+=any(t!=t1 for t,_,_ in tape.patch[id(e)])
            elif r.startswith("held"):
                assert a not in held[x]
                held[x][a]=e
        elif k=="review":
            stats["ordinary_failures"]+=e["failed"]
            stats["failures_executed_first"]+=len(e["first_executed"])
            assert set(e["selected"])<=set(e["first_executed"])
        elif k=="comparison":
            A,C,H,J=(stored["shared",r,x] for r in ("ordinary_reuse","review_C","review_H","review_J"))
            assert A["result"]!=3 and A["trace"][t0]["at"]["action"]==first.after
            assert C["trace"][:t0]==H["trace"][:t0]==J["trace"][:t0]
            assert C["trace"][t0]["at"]["x"]==A["trace"][t0]["at"]["x"]
            for q in e["domain"]:
                t,g=q["tick"],q["goal"]
                assert C["result"]!=3 and not (A["result"]|H["result"]|J["result"])&g
                assert t<=missing_at(A,g)==q["loss_tick"] and A["trace"][t]["at"]["x"][-1]&g
                p=A["trace"][t]["at"]
                assert (q["state"],q["incumbent"])==(p["x"],p["action"])
                seen={p["action"]}
                for r in (C,H,J):
                    if t<len(r["trace"]) and r["trace"][:t]==A["trace"][:t] and r["trace"][t]["at"]["x"]==p["x"]:
                        seen.add(r["trace"][t]["at"]["action"])
                assert set(q["menu"])==set(range(4))-seen
                before={}
                for role,fail,d in q["recurrence"]:
                    sub={"C":C,"H":H,"J":J}[role]
                    assert not sub["result"]&g and sub["trace"]!=A["trace"] and fail==missing_at(sub,g)
                    assert sub["trace"][t]["at"]["action"]==p["action"]
                    assert all(sub["trace"]!=v for v in before.values())
                    before[role]=sub["trace"]
            contexts[x]=e
            stats["reviewed"]+=1
            if e["domain"]:
                stats["domain_nonempty"]+=1
                stats["old_time_available"]+=any(q["tick"]==t1 for q in e["domain"])
                stats["has_earlier_candidate"]+=any(q["tick"]<t1 for q in e["domain"])
                stats["has_before_head_candidate"]+=any(q["tick"]<t0 for q in e["domain"])
        elif k=="allocation":
            alloc=e
            assert set(alloc["open_pool"])=={n for n,q in contexts.items() if q["domain"]}
            assert set(alloc["fixed_pool"])=={n for n,q in contexts.items() if any(p["tick"]==t1 for p in q["domain"])}
            s,paired=alloc["selected"],alloc["fixed_for_slots"]
            assert len(set(s))==len(set(paired))==len(s)==len(paired)==min(
                len(alloc["open_pool"]),len(alloc["fixed_pool"])+len(alloc["extra_pool"]),contract["extra_max"])
            stats["slots"]+=len(s)
            stats["fixed_same_root"]+=sum(m==n for m,n in zip(s,paired,strict=True))
            stats["fixed_different_root"]=sum(m!=n and n in contexts for m,n in zip(s,paired,strict=True))
            stats["fixed_context_complement"]=sum(n not in contexts for n in paired)
        elif k=="old_extra":
            assert x in alloc["fixed_for_slots"] and x not in contexts
            C=stored["shared","reserve_anchor",x]
            A=stored["shared","ordinary_reserve",x]
            other=stored["fixed_place","reserve_complement",x]
            H,J=(other,A) if e["changed"]=="head" else (A,other)
            assert H["trace"][:t1]==J["trace"][:t1]
            y=e["fact"]
            assert (y["anchor"],y["head"],y["joint"])==(C["result"],H["result"],J["result"])
            arms["fixed_place"]["paid_slots"]+=1
        elif k=="question":
            role="fixed_for_slots" if a=="fixed_place" else "selected"
            assert x==alloc[role][e["slot"]]
            assert (a,x) not in questions and x not in ordered[a]
            p,q=e["reading"],e["location"]
            eligible=[v for v in contexts[x]["domain"] if a!="fixed_place" or v["tick"]==t1]
            assert q==eligible[p["index"]]
            assert all(r in ordered[a] for v in p["site_readings"] for r in v["roots"])
            for b,v in p["action_readings"].items():
                assert all(ordered[a][r]["evidence"]["action"]==int(b) for r in v["roots"])
            assert e["action"]==max(q["menu"],key=lambda b:p["action_readings"][str(b)]["learned"])
            s=arms[a]
            s["paid_slots"]+=1
            s["novel_trials"]+=1
            s["questions_earlier_than_old"]+=q["tick"]<t1
            s["questions_before_head"]+=q["tick"]<t0
            s["questions_at_old_but_changed_incumbent"]+=q["tick"]==t1 and old.anchor.action(
                t1,q["state"],stored["shared","ordinary_reuse",x]["trace"][t1]["at"]["base"])!=last.before
            s["position_shift_without_timing_feedback"]+=q["tick"]!=eligible[p["unconditioned"]]["tick"]
            s["position_shift_without_past_trials"]+=q["tick"]!=eligible[p["without_experience"]]["tick"]
            questions[a,x]=e
        elif k=="received":
            q,n=questions[a,x],e["evidence"]
            t,inc,b=q["location"]["tick"],q["location"]["incumbent"],q["action"]
            A,C,H,J=(stored["shared",r,x] for r in ("ordinary_reuse","review_C","review_H","review_J"))
            v=stored[a,"physical_try",x]
            assert A["trace"][:t]==v["trace"][:t] and v["trace"][t]["at"]["x"]==q["location"]["state"]
            assert tape.patch[id(v)]==((t,inc,b),)
            assert n["reference"]==[p["result"] for p in (A,C,H,J)] and n["choice"]==v["result"]
            y=n["choice"]
            good=bool(y&n["goal"]) and all(y!=p and y&p==p for p in n["reference"])
            assert good==e["supported"]
            s=arms[a]
            s["confirmed"]+=good
            s["confirmed_earlier_than_old"]+=good and t<t1
            s["confirmed_before_head"]+=good and t<t0
            s["confirmed_inaccessible_at_old_time"]+=good and not any(v["tick"]==t1 for v in contexts[x]["domain"])
            s["physical_trial_vs_live_"+outcome(y,A["result"])]+=1
            ordered[a][x]=e
            if good:
                witnesses.append(dict(arm=a,case=x,tick=t,action=b,goal=n["goal"],before=inc,
                    actual=n["choice"],reference=n["reference"],old_time_in_domain=any(v["tick"]==t1 for v in contexts[x]["domain"])))
        elif k=="candidates":
            proposed[a,e["phase"]]=e["definitions"]
        elif k=="choice":
            stage,d=e["phase"],e["decision"]
            p=reviews[a,stage]
            assert d["profiles"]=={n:[r["result"] for r in v] for n,v in p.items()}
            assert d["steps"]=={n:sum(len(r["trace"]) for r in v) for n,v in p.items()}
            base=d["profiles"]["current"]
            passed={n for n,v in d["profiles"].items() if v!=base and all(x&y==y for x,y in zip(v,base,strict=True))}
            assert passed==set(d["admissible"])
            assert (not passed and d["role"]=="current") or d["role"] in passed
            role=d["role"]
            s=arms[a]
            s[stage+"_picked_"+role]+=1
            if stage=="whole":
                actual=[]
                for u,v in zip(p["revised"],p["proposal"],strict=True):
                    assert u["case"]==v["case"] and u["case"] not in contexts
                    if tape.patch[id(v)]:
                        t,inc,b=tape.patch[id(v)][0]
                        assert u["trace"][:t]==v["trace"][:t]
                        assert (u["trace"][t]["at"]["action"],v["trace"][t]["at"]["action"])==(inc,b)
                        effect=outcome(v["result"],u["result"])
                        s["independent_edit_"+effect]+=1
                        actual.append(dict(case=v["case"],tick=t,incumbent=inc,action=b,
                            outcome=v["result"],revised=u["result"],prior=stored[a,"whole_current",v["case"]]["result"]))
                    else:
                        assert u["trace"]==v["trace"] and u["result"]==v["result"]
                if role=="proposal":
                    assert actual and proposed[a,stage][role]["kind"]=="mended"
                    s["kept_new_structure"]+=1
                    kept.append(dict(arm=a,edits=actual,decision=d))
                panels[a]=actual
    assert all(q["paid_slots"]==stats["slots"] for q in arms.values())
    for n,q in ordered["uniform_place"].items():
        v=ordered["feedback_place"][n]
        b,c=q["evidence"],v["evidence"]
        if (b["tick"],b["action"])!=(c["tick"],c["action"]):
            stats["feedback_vs_uniform_different_trial"]+=1
            stats["feedback_vs_uniform_"+outcome(c["choice"],b["choice"])]+=1
        else:
            assert b["choice"]==c["choice"]
        stats["feedback_vs_uniform_different_position"]+=b["tick"]!=c["tick"]
        if n in ordered["fixed_place"]:
            v0=ordered["fixed_place"][n]["evidence"]
            stats["feedback_vs_fixed_real_same_root_"+outcome(c["choice"],v0["choice"])]+=1
    assert len(held)==len(contract["zones"])*contract["held_each"]
    for r,group in held.items():
        prior=group["shared"]["result"]
        stats["held_old_complete"]+=prior==3
        for a,v in arms.items():
            row=group[a]
            v["held_complete"]+=row["result"]==3
            v["held_vs_old_"+outcome(row["result"],prior)]+=1
            v["held_new_actions"]+=bool(tape.patch[id(row)])
            v["held_relocated"]+=any(t!=t1 for t,_,_ in tape.patch[id(row)])
        stats["feedback_vs_fixed_retained_"+outcome(group["feedback_place"]["result"],group["fixed_place"]["result"])]+=1
        stats["feedback_vs_uniform_retained_"+outcome(group["feedback_place"]["result"],group["uniform_place"]["result"])]+=1
    for a,v in arms.items():
        v["final_kept_mended"]+=data["final"][a]["kind"]=="mended"
    return dict(seed=data["seed"],history=data["history"],stats=stats,arms=arms,witnesses=witnesses,kept=kept)


def main():
    out=HERE/"analysis1"
    out.mkdir()
    st=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=st["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in st["inputs"].items())
    src,_=historical(c)
    assert src==st["sources"]
    seeds=range(c["seed_start"],c["seed_start"]+c["repeats"]*len(src))
    data=HERE/"run1/data"
    assert {x.name for x in data.iterdir()}=={f"{s}.json.gz" for s in seeds}
    totals,all_,by,life=Counter(),Counter(),{a:Counter() for a in c["arms"]},[]
    for i,s in enumerate(seeds):
        with gzip.open(data/f"{s}.json.gz","rt",encoding="utf8") as file:
            raw=json.load(file)
        assert (raw["seed"],raw["history"])==(s,i//c["repeats"])
        z=inspect(raw,c,src[raw["history"]])
        life.append(z)
        all_.update(z["stats"])
        totals.update(raw["totals"])
        for a in c["arms"]:
            by[a].update(z["arms"][a])
    assert totals==end["totals"]
    write(out/"summary.json",dict(stats=all_,arms=by,seeds=life))
    print(json.dumps(dict(stats=all_,arms=by),indent=2))


if __name__=="__main__":
    main()
