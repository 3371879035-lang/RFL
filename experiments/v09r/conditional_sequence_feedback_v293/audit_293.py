"""Recover every action, matched contrast and retained whole policy from native receipts."""
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from math import isclose
import gzip
import json

from run_293 import HERE, REPO, compile_recipe, digest, source_recipes, study, tally, write
from rfl_applicability import Applicable, Memory, Trial
from rfl_sequences import Program
from audit_286 import physical, encode
from review import rr


class RecordedSession:
    def __init__(self,row,tape,actor):
        self.row,self.tape,self.answer = row,tape,rr(row)
        changed = []
        for s in self.answer.trace:
            v = s.at
            if isinstance(actor,Program):
                a = actor.anchor.action(v.t,v.x,v.base)
                i = len(changed)
                if i < len(actor.moves):
                    m = actor.moves[i]
                    if m.tick==v.t and m.before==a:
                        okay = True
                        if isinstance(actor,Applicable):
                            if i==0:
                                p = actor.memory.at_head(v.x)
                                okay = dict(context_single=p.head,direct_end=p.whole,factorized=p.revised)[actor.mode]>0
                            else:
                                okay = actor.memory.at_later(v.x)[0]>0
                        if okay:
                            a = m.after
                            changed.append(v.t)
            else:
                a = actor.action(v.t,v.x,v.base)
            assert v.action==a
        tape.applied[id(row)] = tuple(changed)

    def pause(self,t):
        q = self.answer.trace
        return min(t,len(q)),q[t].at if t<len(q) else None

    def finish(self):
        assert self.tape.queue.popleft() is self.row
        return self.answer


class Tape:
    def __init__(self,z):
        self.worlds = z["worlds"]
        self.queue = deque(q for q in z["events"] if q["kind"]=="run")
        self.by_root = defaultdict(deque)
        self.applied = {}
        for q in self.queue:
            self.by_root[q["case"]].append(q)

    def allocate(self,offset,n,region):
        q = tuple(range(offset,offset+n))
        assert all(str(k) in self.worlds for k in q)
        return q

    def session(self,root,actor,override=None):
        assert override is None
        return RecordedSession(self.by_root[root].popleft(),self,actor)


def changed(reference,y):
    return "same" if reference==y else "trade" if reference&~y and y&~reference else (
        "new_loses" if reference&~y else "new_gains")


def difference(first,second):
    return any(x["at"]["action"]!=y["at"]["action"] for x,y in zip(first["trace"],second["trace"]))


def yes(mean):
    return mean>0


def inspect(z,c,shape):
    tape = Tape(z)
    events = z["events"]
    program = compile_recipe(shape)
    front,tail = program.moves
    rebuilt = study(tape,z["seed"],z["recipe"],shape,c)
    assert encode(rebuilt)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.queue and all(not b for b in tape.by_root.values())
    for q in events:
        if q["kind"]=="run":
            physical(q,z["worlds"][str(q["case"])])

    turns,facts,stages = {},[],[]
    stats = Counter()
    arms = {a:Counter() for a in c["arms"]}
    observations = defaultdict(dict)
    all_runs = defaultdict(lambda: defaultdict(list))
    held = defaultdict(dict)
    witnesses = []
    for row in events:
        k = row["kind"]
        root = row.get("case")
        arm = row.get("arm")
        phase = row["stage"]
        if k=="front":
            assert root not in turns
            turns[root] = row
        elif k=="run":
            r = row["role"]
            if arm=="shared" and r.startswith("study_"):
                assert root in turns
                turn = turns[root]
                if r!="study_C":
                    assert turn["ask"] and "study_C" in observations[root]
                assert r not in observations[root]
                observations[root][r] = row
            if phase<2 and arm=="shared":
                for a in arms.values():
                    a["paid_learning_steps"] += len(row["trace"])
                    if r=="study_C":
                        for b in c["cost_landmarks"]:
                            a[f"ordinary_success_by_{b}"] += (
                                a["paid_learning_steps"]<=b and row["result"]==3)
            if phase<2 and arm in arms:
                a = arms[arm]
                a["paid_learning_steps"] += len(row["trace"])
                if r.startswith("whole_"):
                    all_runs[phase,arm][r.removeprefix("whole_")].append(row)
                if r=="ordinary_after":
                    a[f"future_stage{phase}_both_goals"] += row["result"]==3
                    a[f"future_stage{phase}_two_actions"] += len(tape.applied[id(row)])==2
                    for b in c["cost_landmarks"]:
                        a[f"ordinary_success_by_{b}"] += (
                            a["paid_learning_steps"]<=b and row["result"]==3)
            if phase==2:
                key = (arm,r)
                assert key not in held[root]
                held[root][key] = row
        elif k=="feedback":
            v = observations[root]
            assert set(v)=={"study_"+a for a in "CHJ"} and turns[root]["ask"]
            assert root not in {r.root for r in facts}
            c0,h,j = (v["study_"+a] for a in "CHJ")
            for q in (h,j):
                assert q["trace"][:front.tick]==c0["trace"][:front.tick]
                assert q["trace"][front.tick]["at"]["action"]==front.after
            x = c0["trace"][front.tick]["at"]["x"]
            got = len(tape.applied[id(j)])==2
            later = None
            if got:
                assert h["trace"][:tail.tick]==j["trace"][:tail.tick]
                later = h["trace"][tail.tick]["at"]["x"]
                assert later==j["trace"][tail.tick]["at"]["x"]
            else:
                assert h["trace"]==j["trace"]
            expected = dict(root=root,early=x,later=later,anchor=c0["result"],head=h["result"],joint=j["result"])
            assert row["trial"]==expected
            facts.append(Trial(root,tuple(x),tuple(later) if later is not None else None,
                               c0["result"],h["result"],j["result"]))
            stats[f"triple_stage{phase}"] += 1
            stats[f"opportunity_stage{phase}"] += got
            if got:
                stats["actual_tail_"+changed(h["result"],j["result"])] += 1
            else:
                stats["actual_head_without_tail_"+changed(c0["result"],h["result"])] += 1
        elif k=="memory":
            m=Memory.from_trials(facts,c["neighbors"])
            assert len(m.later)==sum(r.later is not None for r in facts)
            assert row["changes"]==encode(m.revisions)
            for r,d in m.revisions:
                f=next(b for b in facts if b.root==r)
                assert f.later is not None or d==0
            stages.append(m)
        elif k=="choice":
            p = row["decision"]
            all_ = all_runs[phase,arm]
            outcomes = {n:[r["result"] for r in rows] for n,rows in all_.items()}
            assert outcomes==p["profiles"]
            roots = {tuple(r["case"] for r in v) for v in all_.values()}
            assert len(roots)==1 and not any(k in turns for k in next(iter(roots)))
            assert {n:sum(len(x["trace"]) for x in rows) for n,rows in all_.items()}==p["steps"]
            base=outcomes["current"]
            eligible={n for n,v in outcomes.items() if v!=base and all((x&y)==y for x,y in zip(v,base,strict=True))}
            pick=p["role"]
            assert eligible==set(p["admissible"])
            assert (not eligible and pick=="current") or pick in eligible
            arms[arm][f"stage{phase}_pick_"+pick] += 1
    assert len(stages)==2 and len(held)==len(c["panel_zones"])*c["held_each"]
    assert len(facts)==sum(r["ask"] for r in turns.values())
    assert z["totals"]==tally(events)
    new, earlier = stages[-1],stages[0]
    mreach = len(new.later)/len(new.trials) if new.trials else 0.
    for root,runs in held.items():
        c0,h,j = (runs["shared","held_"+a] for a in ("anchor","head","joint"))
        r0,rh,rj = [r["result"] for r in (c0,h,j)]
        assert root not in turns
        stats["held_anchor_both"] += r0==3
        stats["held_head_both"] += rh==3
        stats["held_joint_both"] += rj==3
        able = len(tape.applied[id(h)])==1
        reached = len(tape.applied[id(j)])==2
        if able:
            assert c0["trace"][:front.tick]==h["trace"][:front.tick]==j["trace"][:front.tick]
            x = c0["trace"][front.tick]["at"]["x"]
            f, f0 = new.at_head(x), earlier.at_head(x)
            assert not set(f.roots)&{root} and set(f.roots)<={r.root for r in new.trials}
            assert isclose(f.revised,f.head+f.reach*f.tail,abs_tol=1e-13)
            stats["held_head_eligible"] += 1
            stats["held_tail_reached_given_head"] += reached
            stats["reach_Brier_sum"] += (f.reach-int(reached))**2
            stats["reach_global_Brier_sum"] += (mreach-int(reached))**2
            stats["head_factor_not_direct"] += yes(f.revised)!=yes(f.whole)
            stats["factor_head_change_after_second_stage"] += yes(f.revised)!=yes(f0.revised)
            if reached:
                assert h["trace"][:tail.tick]==j["trace"][:tail.tick]
                ta = h["trace"][tail.tick]["at"]["x"]
                v,from_roots = new.at_later(ta)
                assert set(from_roots)<={r.root for r in new.later}
                stats["tail_permission_changes_between_stages"] += yes(v)!=yes(earlier.at_later(ta)[0])
                stats["tail_suggestion_"+changed(rh,rj)+("_yes" if yes(v) else "_no")] += 1
            else:
                assert h["trace"]==j["trace"]
        for a,q in arms.items():
            active = runs[a,"held_live"]
            candidate = runs[a,"held_frozen_proposal"]
            applied = tape.applied[id(candidate)]
            assert applied in ((),(front.tick,),(front.tick,tail.tick))
            expected = (c0,h,j)[len(applied)]
            assert candidate["trace"]==expected["trace"] and candidate["result"]==expected["result"]
            q["held_live_both"] += active["result"]==3
            q["held_proposal_both"] += candidate["result"]==3
            q["held_live_vs_anchor_"+changed(r0,active["result"])] += 1
            q["held_proposal_vs_anchor_"+changed(r0,candidate["result"])] += 1
            q["held_proposal_started"] += bool(applied)
            q["held_proposal_full"] += len(applied)==2
            q["held_proposal_head_but_no_opportunity"] += bool(applied) and not reached
        a,b = (runs[u,"held_frozen_proposal"] for u in ("direct_end","factorized"))
        effect = changed(a["result"],b["result"])
        stats["factor_proposal_vs_direct_"+effect] += 1
        if difference(a,b):
            stats["factor_proposal_actual_action_change"] += 1
            stats["factor_proposal_different_action_"+effect] += 1
            if effect!="same" and len(witnesses)<8:
                witnesses.append(dict(case=root,kind="held_proposals",direct=a["result"],factor=b["result"],
                    established=[r0,rh,rj],effects=effect,before=asdict(f),
                    direct_moves=tape.applied[id(a)],factor_moves=tape.applied[id(b)]))
        a,b = (runs[u,"held_live"] for u in ("direct_end","factorized"))
        stats["factor_live_vs_direct_"+changed(a["result"],b["result"])] += 1
        stats["factor_live_actual_action_difference"] += difference(a,b)
    for a,q in arms.items():
        q["final_"+z["final"][a]["kind"]] += 1
    return dict(seed=z["seed"],recipe=z["recipe"],stats=stats,arms=arms,final=z["final"],examples=witnesses)


def main():
    out=HERE/"analysis1"
    out.mkdir()
    start=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=start["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/p)==h for p,h in start["inputs"].items())
    recipes,_=source_recipes(c)
    assert recipes==start["recipes"]
    entries=range(c["seed_start"],c["seed_start"]+len(recipes)*c["repeats"])
    data=HERE/"run1/data"
    assert {p.name for p in data.iterdir()}=={f"{i}.json.gz" for i in entries}
    totals, stats, arms, rows = Counter(),Counter(),{a:Counter() for a in c["arms"]},[]
    for i,seed in enumerate(entries):
        with gzip.open(data/f"{seed}.json.gz","rt",encoding="utf8") as f:
            z=json.load(f)
        rid=i//c["repeats"]
        assert z["recipe"]==rid and z["seed"]==seed
        q=inspect(z,c,recipes[rid]["program"])
        rows.append(q)
        totals.update(z["totals"])
        stats.update(q["stats"])
        for a in arms:
            arms[a].update(q["arms"][a])
    assert totals==end["totals"]
    write(out/"summary.json",dict(stats=stats,arms=arms,seeds=rows))
    print(json.dumps(dict(stats=stats,arms=arms),indent=2))


if __name__=="__main__":
    main()
