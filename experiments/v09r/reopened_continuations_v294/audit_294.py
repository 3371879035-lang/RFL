"""Trace failure to its same-prefix experiment, actual whole selection and subsequent use."""
from collections import Counter, defaultdict, deque
import gzip
import json

from run_294 import HERE, REPO, digest, historical, restore, study, write
from rfl_applicability import Applicable
from rfl_reopen import Flexible
from rfl_sequences import Program
from audit_286 import physical, encode
from review import rr


class SessionTape:
    def __init__(self,row,tape,policy):
        self.row,self.tape,self.run = row,tape,rr(row)
        acts = []
        novel = False
        s = policy.known if isinstance(policy,Flexible) else policy
        for step in self.run.trace:
            v = step.at
            if isinstance(s,Program):
                expected = s.anchor.action(v.t,v.x,v.base)
                i = len(acts)
                if i < len(s.moves):
                    m = s.moves[i]
                    if m.tick==v.t and expected==m.before:
                        yes = True
                        action = m.after
                        if isinstance(s,Applicable):
                            if i==0:
                                p = s.memory.at_head(v.x)
                                yes = (p.revised if s.mode=="factorized" else p.whole)>0
                            else:
                                yes = s.memory.at_later(v.x)[0]>0
                                if isinstance(policy,Flexible):
                                    reference,candidates = policy.read(v.x)
                                    if candidates:
                                        other = max(candidates,key=candidates.__getitem__)
                                        if candidates[other]>max(reference,0.):
                                            yes,action,novel=True,other,True
                        if yes:
                            expected = action
                            acts.append((v.t,action))
            else:
                expected = s.action(v.t,v.x,v.base)
            assert v.action==expected
        tape.changes[id(row)]=(tuple(acts),novel)

    def finish(self):
        assert self.tape.order.popleft() is self.row
        return self.run


class Tape:
    def __init__(self,z):
        self.z = z
        self.order = deque(r for r in z["events"] if r["kind"]=="run")
        self.by_case = defaultdict(deque)
        self.changes = {}
        for r in self.order:
            self.by_case[r["case"]].append(r)

    def allocate(self,offset,n,zone):
        q = tuple(range(offset,offset+n))
        assert all(str(x) in self.z["worlds"] for x in q)
        return q

    def session(self,root,actor,override=None):
        assert override is None
        return SessionTape(self.by_case[root].popleft(),self,actor)


def direction(y, reference):
    if reference & ~y:
        return "trade" if y & ~reference else "loss"
    return "gain" if y!=reference else "same"


def inspect(z,c,source):
    tape = Tape(z)
    model = study(tape,z["seed"],z["history"],source,c)
    assert encode(model)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.order and all(not x for x in tape.by_case.values())
    _,initial = restore(source,c["neighbors"])
    first,tail = initial.moves
    arms = {a:Counter() for a in c["arms"]}
    shared = Counter()
    witnesses, keeps = [], []
    rows, comparisons, questions, facts, slots = {}, {}, {}, defaultdict(dict), None
    offered, panel = {}, defaultdict(lambda: defaultdict(list))
    held = defaultdict(dict)
    for e in z["events"]:
        k,a,x = e["kind"],e.get("arm","shared"),e.get("case")
        if k=="run":
            physical(e,z["worlds"][str(x)])
            r = e["role"]
            assert (a,r,x) not in rows
            rows[a,r,x]=e
            # A cost landmark refers to physics incurred by that method alone, not parallel arms.
            if not r.startswith("held"):
                for t in (arms.values() if a=="shared" else (arms[a],)):
                    t["learning_steps"] += len(e["trace"])
                    if r.startswith("ordinary_"):
                        for j in c["step_landmarks"]:
                            t[f"both_goals_before_{j}"] += t["learning_steps"]<=j and e["result"]==3
            if r.startswith(("whole_","recheck_")):
                ph,role = r.split("_",1)
                panel[a,ph][role].append(e)
            if r=="ordinary_after":
                arms[a]["post_novel"] += tape.changes[id(e)][1]
                arms[a]["post_complete"] += e["result"]==3
            if r.startswith("held"):
                assert a not in held[x]
                held[x][a]=e
        elif k=="challenge_bank":
            assert set(e["selected"])<=set(e["after_head"])
            shared["known_live_failures"]+=e["actual_failures"]
            shared["known_failures_after_first"]+=len(e["after_head"])
            assert len(e["selected"])<=c["main_queries_each"]
        elif k=="comparison":
            live=rows["shared","ordinary_reuse",x]
            c0,h,j = (rows["shared","challenge_"+n,x] for n in ("anchor","head","joint"))
            assert live["result"]!=3 and tape.changes[id(live)][0][0]==(first.tick,first.after)
            n = e["trial"]
            assert (n["anchor"],n["head"],n["joint"])==(c0["result"],h["result"],j["result"])
            s,t = first.tick,tail.tick
            assert c0["trace"][:s]==h["trace"][:s]==j["trace"][:s]
            assert n["early"]==c0["trace"][s]["at"]["x"]
            opts=tape.changes[id(j)][0]
            assert len(opts)==(1 if n["later"] is None else 2)
            if len(opts)==2:
                assert h["trace"][:t]==j["trace"][:t]
                assert n["later"]==h["trace"][t]["at"]["x"]==j["trace"][t]["at"]["x"]
                g=n["later"][-1] & ~h["result"] & ~j["result"]
            else:
                assert h["trace"]==j["trace"]
                g=0
            assert e["goal"]==g
            if e["state"]=="unresolved_after_tail":
                assert g and c0["result"]!=3
            shared[e["state"]]+=1
            shared["challenged"]+=1
            shared["anchor_vs_adopted_"+direction(c0["result"],live["result"])]+=1
            shared["head_vs_joint_"+direction(h["result"],j["result"])]+=1
            comparisons[x]=e
        elif k=="slots":
            assert slots is None
            slots = e
            assert e["count"]==min(len(e["problem"]),len(e["old_context"]),c["extra_max"])
            assert set(e["problem"])=={x for x,u in comparisons.items() if u["state"]=="unresolved_after_tail"}
        elif k=="old_feedback":
            c0,hj,other = (rows[u,v,x] for u,v in (("shared","reserve_anchor"),("shared","ordinary_reserve"),
                                                ("scope_only","reserve_complement")))
            h,j=(other,hj) if e["other"]=="head" else (hj,other)
            assert h["trace"][:tail.tick]==j["trace"][:tail.tick]
            assert e["trial"]["anchor"]==c0["result"] and e["trial"]["head"]==h["result"]
            assert e["trial"]["joint"]==j["result"] and x in slots["old_context"][:slots["count"]]
            arms["scope_only"]["one_new_question"]+=1
        elif k=="question":
            assert x == slots["problem"][e["slot"]] and e["slot"]==len(facts[a])
            assert x not in facts[a] and (a,x) not in questions
            assert set(e["eligible"])==set(range(4))-{tail.before,tail.after}
            assert e["goal"]==comparisons[x]["goal"] and e["state"]==comparisons[x]["trial"]["later"]
            for action,w in e["reason"].items():
                assert len(set(w["roots"]))==len(w["roots"])<=c["neighbors"]
                assert all(facts[a][r]["proof"]["action"]==int(action) for r in w["roots"])
            best=max(e["eligible"],key=lambda i:e["reason"][str(i)]["unconditioned"])
            assert best==e["without_feedback"]
            if a=="open_feedback":
                best=max(e["eligible"],key=lambda i:e["reason"][str(i)]["informed"])
            assert best==e["selected"]
            q=arms[a]
            q["one_new_question"]+=1
            q["question_uses_observed_outcomes"]+=any(w["roots"] for w in e["reason"].values())
            q["removed_feedback_changes_question"]+=e["selected"]!=e["without_feedback"]
            questions[a,x]=e
        elif k=="new_feedback":
            q,n = questions[a,x],e["proof"]
            t = comparisons[x]["trial"]
            h,r = rows["shared","challenge_head",x],rows[a,"new_tail",x]
            assert h["trace"][:tail.tick]==r["trace"][:tail.tick]
            assert (n["anchor"],n["head"],n["old"])==(t["anchor"],t["head"],t["joint"])
            assert n["where"]==r["trace"][tail.tick]["at"]["x"]==q["state"]
            assert n["tried"]==r["result"] and n["action"]==r["trace"][tail.tick]["at"]["action"]==q["selected"]
            y = r["result"]
            faithful=bool(y&q["goal"]) and all(y!=n[k] and (y&n[k])==n[k] for k in ("anchor","head","old"))
            assert faithful==e["supports"]
            arms[a]["supported_new_action"]+=faithful
            arms[a]["new_vs_old_"+direction(y,n["old"])]+=1
            arms[a]["new_vs_deployed_"+direction(y,rows["shared","ordinary_reuse",x]["result"])]+=1
            facts[a][x]=e
            if faithful:
                witnesses.append(dict(case=x,arm=a,before=n["where"],ends=[n[k] for k in ("anchor","head","old","tried")],
                                      chosen=n["action"],goal=q["goal"],off=q["without_feedback"]))
        elif k=="offered":
            offered[a,e["phase"]]=e["actors"]
        elif k=="selection":
            phase,q=e["phase"],e["decision"]
            subset=panel[a,phase]
            assert q["profiles"]=={l:[r["result"] for r in table] for l,table in subset.items()}
            assert q["steps"]=={l:sum(len(r["trace"]) for r in table) for l,table in subset.items()}
            assert len({tuple(r["case"] for r in v) for v in subset.values()})==1
            role=q["role"]
            base=q["profiles"]["current"]
            allowed={l for l,v in q["profiles"].items() if v!=base and all(b&y==y for b,y in zip(v,base,strict=True))}
            assert allowed==set(q["admissible"])
            assert (not allowed and role=="current") or role in allowed
            t=arms[a]
            t[phase+"_choice_"+role]+=1
            chosen=offered[a,phase][role]
            if phase=="whole" and a!="scope_only":
                ability=sum(tape.changes[id(u)][1] for u in subset["proposal"])
                t["whole_distinct_open_cases"]+=ability
                t["whole_open_candidate_actuated"]+=ability>0
            if phase=="whole" and chosen["kind"]=="open":
                assert ability>0
                t["actually_promoted_open"]+=1
                keeps.append(dict(arm=a,roots=[r["case"] for r in subset[role]],tested_novel=ability,
                                  selection=q,chosen=chosen))
    assert len(held)==len(c["zones"])*c["held_each"]
    assert set(facts["open_uniform"])==set(facts["open_feedback"])==set(slots["problem"][:slots["count"]])
    assert all(u["one_new_question"]==slots["count"] for u in arms.values())
    for root,u in facts["open_uniform"].items():
        v=facts["open_feedback"][root]
        s,t=u["proof"],v["proof"]
        if t["action"]==s["action"]:
            assert t["tried"]==s["tried"]
        else:
            shared["new_actions_differ"]+=1
            shared["open_feedback_vs_uniform_"+direction(t["tried"],s["tried"])]+=1
    for root,group in held.items():
        r=group["shared"]["result"]
        shared["held_prior_complete"]+=r==3
        for a,q in arms.items():
            g=group[a]
            q["held_complete"]+=g["result"]==3
            q["held_novel"]+=tape.changes[id(g)][1]
            q["held_vs_prior_"+direction(g["result"],r)]+=1
        for a in ("open_uniform","open_feedback"):
            arms[a]["held_vs_scope_"+direction(group[a]["result"],group["scope_only"]["result"])]+=1
    for a,q in arms.items():
        q["settled_open"]+=z["settled"][a]["kind"]=="open"
    return dict(seed=z["seed"],history=z["history"],stats=shared,arms=arms,witnesses=witnesses,
                keeps=keeps,settled=z["settled"])


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=start["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    sources,_=historical(c)
    assert sources==start["sources"]
    runs=range(c["seed_start"],c["seed_start"]+len(sources)*c["repeats"])
    data=HERE/"run1/data"
    assert {p.name for p in data.iterdir()} == {f"{i}.json.gz" for i in runs}
    cases,totals,stats,arms=[],Counter(),Counter(),{a:Counter() for a in c["arms"]}
    for i,s in enumerate(runs):
        with gzip.open(data/f"{s}.json.gz","rt",encoding="utf8") as file:
            z=json.load(file)
        assert z["seed"]==s and z["history"]==i//c["repeats"]
        q=inspect(z,c,sources[z["history"]])
        cases.append(q)
        stats.update(q["stats"])
        for a,x in q["arms"].items():
            arms[a].update(x)
        totals.update(z["totals"])
    assert totals==end["totals"]
    write(out/"summary.json",dict(stats=stats,arms=arms,seeds=cases))
    print(json.dumps(dict(stats=stats,arms=arms),indent=2))


if __name__=="__main__":
    main()
