"""Read the three-stage physical record; no new simulator calls or learning labels."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json

from run_308 import (C,OLD,OLD307,OUT,REPO,V306,V307,HERE,Book,Evidence,arrived,archive_memory,
                     candidates,digest,entry_records,fact,fingerprint,follow_question,loss_after,
                     normalize,question,read,recovery_node,rr,select,subset_value,write)
from audit_296 import physical,relation
from rfl_causal_scope import new_facts,prior_of


def beginning(z):
    for e in z["events"]:
        if e["kind"]=="cycle" and e["wave"]>0:
            break
        if e["kind"]=="run" and (e["role"]=="ordinary_basis" or e["arm"]=="live" and
                               e["role"] in ("ordinary_live","probe_open","probe_tail")):
            yield from new_facts(e)


def follows(row,token):
    return [e for e in row["edits"] if e.get("token")==token and e["kind"]=="follow"]


def entry_at(row,token):
    return next((e for e in row["edits"] if e.get("token")==token and e["kind"]=="entry"),None)


def held_pair(rows,tokens,counts,witness,s,w,r):
    f,one,repeat,state=(rows[k] for k in ("feedback","first_only","repeat","state_only"))
    fs={a:entry_at(rows[a],tokens[a]) for a in tokens}
    expected=tuple(fs["feedback"][k] for k in ("tick","goal","prior","action")) if fs["feedback"] else None
    for e in fs.values():
        assert (tuple(e[k] for k in ("tick","goal","prior","action")) if e else None)==expected
    for a,role in rows.items():
        counts["both_"+a]+=role["result"]==3
        if a in tokens:
            edits=follows(role,tokens[a])
            counts["actual_follow_"+a]+=sum(e["prior"]!=e["action"] for e in edits)
            counts["multi_follow_"+a]+=sum(e["prior"]!=e["action"] for e in edits)>=2
    for comparator in ("first_only","repeat","state_only","inherited","installed"):
        b=rows[comparator]
        key="feedback_vs_"+comparator
        outcome=relation(f["result"],b["result"])
        counts[key+"_"+outcome]+=1
        different=f["trace"]!=b["trace"]
        counts[key+"_different_trace"]+=different
        if comparator in tokens and different:
            assert expected is not None
            t=next(j for j,(u,v) in enumerate(zip(f["trace"],b["trace"])) if u!=v)
            assert t>expected[0]
            witness.setdefault(key+"_"+outcome,dict(seed=s,wave=w,case=r,entry=fs["feedback"],first_difference=t,
                feedback_outcome=f["result"],other_outcome=b["result"],
                actual_feedback_edits=follows(f,tokens["feedback"]),
                other_edits=follows(b,tokens[comparator])))
    if expected:
        counts["entry_shared"]+=1
        t,g,_,_=expected
        assert all(rows[k]["trace"][:t+1]==f["trace"][:t+1] for k in tokens)
        if not one["result"]&g and not fact(r,one["trace"][t]).lost&g and loss_after(one,g,t) is not None:
            counts["first_only_later_lost"]+=1
            for role in tokens:
                counts["kept_recurrent_target_"+role]+=bool(rows[role]["result"]&g)
                counts["kept_recurrent_target_without_loss_"+role]+=(bool(rows[role]["result"]&g) and
                    subset_value(one["result"],rows[role]["result"])==1)


def check(pair):
    i,s=pair
    z=read(OUT/"data"/f"{s}.json.gz")
    old=read(V307/"run2/data"/f"{OLD307['seed_start']+i}.json.gz")
    earlier=read(V306/"run1/data"/f"{OLD['seed_start']+i}.json.gz")
    assert (z["seed"],z["index"],z["source_seed"])==(s,i,old["seed"])
    mem,entry=archive_memory(old,prior_of(beginning(earlier)),C)
    follow=[]
    phases={}
    witnesses={}
    count=Counter()
    current="inherited"
    for index,e in enumerate(z["events"]):
        kind=e["kind"]
        if kind=="cycle":
            wave=e["wave"]
            assert e["current"]==current and e["world"]==C["worlds"][wave]
            visits,groups,panels,trial={},defaultdict(dict),defaultdict(list),{}
            nodes,used=[],set()
            pool=None
            phases[wave]=stat=Counter()
            phases[wave].update({"ordinary_with_retained_edit":0})
        elif kind=="run":
            r=e["case"]; role=e["role"]
            physical(e,z["worlds"][str(r)])
            for edit in e["edits"]:
                t=edit["tick"]
                assert e["trace"][t]["at"]["action"]==edit["action"]
            count.update({"episodes":1,"steps":len(e["trace"]),role:1})
            if role=="ordinary":
                visits[r]=e
                mem.receive(e)
                stat["ordinary_with_retained_edit"]+=any(q.get("token")==current for q in e["edits"])
            elif role in ("entry_reference","entry_trial","follow_trial"):
                trial[role]=e
            elif role.startswith("panel_"):
                panels[role[6:]].append(e)
            elif role.startswith("held_"):
                row=groups[r]
                row[role[5:]]=e
                if len(row)==len(C["drafts"])+2:
                    stat["held"]+=1
                    held_pair(row,tokens,stat,witnesses,s,wave,r)
            stat["verification_steps" if role.startswith("panel_") else
                 "held_steps" if role.startswith("held_") else "practice_steps"]+=len(e["trace"])
        elif kind=="entry_question":
            if pool is None:
                pool={r:candidates(q) for r,q in visits.items() if candidates(q)}
            q=e["proposal"]
            assert normalize(question(mem.reading(),pool))==q
            pool.pop(q["root"])
            stat["entry_questions"]+=1
        elif kind=="entry_answer":
            a,b=[trial.pop(j) for j in ("entry_reference","entry_trial")]
            r,t,g=q["root"],q["tick"],q["target"]
            assert a["case"]==b["case"]==e["root"]==r and visits[r]["trace"][:t]==a["trace"][:t]==b["trace"][:t]
            p,v=(fact(r,k["trace"][t]) for k in (a,b))
            assert (p.action,v.action)==(q["original"],q["alternate"]) and list(p.x)==q["x"]==list(v.x)
            result=entry_records(r,p.x,p.action,v.action,g,p.lost,v.lost)
            assert e["evidence"]==normalize(asdict(result))
            entry.append(result)
            mem.receive(a)
            mem.receive(b)
            saved=bool(p.lost&g and not v.lost&g)
            assert saved==e["kept_step"]
            n=recovery_node(index,r,(t,p.action,v.action,g),((t,v.action),),b,t) if saved else None
            assert e["node"]==(n.index if n else None) and e["recurrence"]==(n.failure if n else None)
            if n:
                nodes.append(n)
            stat["entry_saved_at_step"]+=saved
            stat["entry_saved_but_recurred"]+=n is not None
        elif kind=="follow_question":
            node,q2=follow_question(nodes,used,mem.reading(),Book(follow,C["neighbors"],True))
            assert normalize(q2)==e["proposal"]
            r,t,b=q2["root"],q2["tick"],q2["alternate"]
            assert r not in q2["heldout_support"] and node.trace[t].at.x[-1]&q2["goal"]
            used.add((node.index,t,b))
            stat["follow_questions"]+=1
            stat["follow_asked_before_next_original_loss"]+=t<q2["recurrence"]
            stat["follow_asked_after_more_than_one_step"]+=t>node.sequence[0][0]+1
            stat["trial_depth_"+str(len(node.sequence)+1)]+=1
        elif kind=="follow_answer":
            a=trial.pop("follow_trial")
            r,t,b,g=(q2[k] for k in ("root","tick","alternate","goal"))
            assert e["base"]==node.index and node.raw["trace"][:t]==a["trace"][:t]
            assert a["trace"][t]["at"]["action"]==b and a["case"]==r
            v=Evidence(r,q2["prior"],g,b,q2["state"],q2["response"],subset_value(node.raw["result"],a["result"]))
            assert normalize(asdict(v))==e["evidence"] and [node.raw["result"],a["result"]]==e["outcomes"]
            follow.append(v)
            mem.receive(a)
            n=recovery_node(index,r,node.origin,(*node.sequence,(t,b)),a,t)
            child=n if n and n.failure>node.failure else None
            assert e["child"]==(child.index if child else None)
            if child:
                nodes.append(child)
            stat["follow_delayed_loss"]+=child is not None
            stat["follow_target_kept_at_end"]+=bool(a["result"]&g)
            stat["follow_paired_"+relation(a["result"],node.raw["result"])]+=1
            if len(node.sequence)>1 and v.value==1:
                witnesses.setdefault("earned_third_or_later_move",dict(seed=s,wave=wave,root=r,
                    origin=node.origin,prior_sequence=node.sequence,question=q2,answer=e))
        elif kind=="drafts":
            assert e["current"]==current and (e["entry_count"],e["follow_count"])==(len(entry),len(follow))
            assert (e["entry"],e["follow"])==(fingerprint(entry),fingerprint(follow))
            tokens=e["tokens"]
            local=Book(follow,C["neighbors"],True)
            state=Book(follow,C["neighbors"],False)
            for p in panels.values():
                assert not p
        elif kind=="adopt":
            profiles={p:tuple(r["result"] for r in q) for p,q in panels.items()}
            steps={p:sum(len(r["trace"]) for r in q) for p,q in panels.items()}
            verdict=e["decision"]
            assert normalize(select(profiles,steps,verdict["priority"]))==verdict
            for role,token in tokens.items():
                for row in panels[role]:
                    initial=entry_at(row,token)
                    for e2 in follows(row,token):
                        assert initial is not None
                        t=e2["tick"]
                        replay=rr(row).trace
                        x=replay[t].at.x
                        t0=initial["tick"]
                        origin=(t0,initial["prior"],initial["action"],initial["goal"])
                        state_,response=arrived(x,origin,replay[t0],replay[t-1])
                        actual=(state if role=="state_only" else local).best(state_,e2["prior"],e2["goal"],response)
                        assert normalize(actual)==e2["read"]
                        assert (e2["state"],e2["response"])==(list(state_),list(response))
                        expected=initial["action"] if role=="repeat" else actual[0]
                        assert e2["action"]==expected
            chosen=verdict["role"]
            stat["chosen_"+chosen]+=1
            if chosen!="current":
                current=tokens[chosen]
                witnesses.setdefault("installed_"+chosen,dict(seed=s,wave=wave,choice=e,
                    cases=[dict(root=x["case"],before=x["result"],after=y["result"],edits=y["edits"])
                           for x,y in zip(panels["current"],panels[chosen]) if x["result"]!=y["result"]]))
            assert current==e["chosen"]
    assert count==z["counts"] and z["final"]==current
    return dict(seed=s,phases=phases,counts=count,witnesses=witnesses)


def main():
    output=HERE/"analysis1"
    output.mkdir()
    meta=json.loads((OUT/"start.json").read_bytes())
    end=json.loads((OUT/"exit.json").read_bytes())
    assert end["code"]==end["parameter_updates"]==0 and all(digest(REPO/f)==h for f,h in meta["inputs"].items())
    rows=[]
    counts=Counter()
    phases=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=C["workers"]) as ex:
        for v in ex.map(check,meta["seeds"]):
            rows.append(v)
            counts.update(v["counts"])
            for stage,stat in v["phases"].items():
                phases[stage].update(stat)
    assert counts==end["totals"]
    write(output/"summary.json",dict(lives=len(rows),inputs=len(meta["inputs"]),totals=counts,phases=phases))
    write(output/"per_life.json",rows)


if __name__=="__main__":
    main()
