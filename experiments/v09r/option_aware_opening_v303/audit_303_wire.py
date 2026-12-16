"""Reconcile complete menus, root-excluded targets, and actual opening/response decisions."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json

from run_303 import HERE,REPO,digest,donor_book,normalize,restore_menu,rr,snapshot,study,write
from audit_296 import physical,relation
from audit_302 import TraceArena,TraceSession
from rfl_applicability import sign
from rfl_live_response import Responses
from rfl_option_opening import OptionActor


class OptionTrace(TraceSession):
    def finish(self):
        assert self.ordered.popleft() is self.raw
        q=rr(self.raw)
        commit=None
        for i,p in enumerate(q.trace):
            a=p.at
            result,e=self.program.decide(a.t,a.x,a.base,q.trace[:i],commit)
            assert result==a.action
            if e is not None:
                if e["kind"]=="opening":
                    assert commit is None
                    commit=e
                self.journal.append(e)
        return q


class Arena(TraceArena):
    def session(self,root,actor):
        kind=OptionTrace if isinstance(actor,OptionActor) else TraceSession
        return kind(self.by_root[root].popleft(),actor,self.ordered)


def validate(raw,known,singles,continuations,menu):
    o=menu.opening
    t=o.tick
    for a,k in enumerate(raw["branches"]):
        u=known if a==o.tried else singles[a]
        s=u["trace"][t]["at"]
        assert u["trace"][:t]==known["trace"][:t] and (s["action"],tuple(s["x"]))==(a,o.x)
        assert k["ending"]==u["result"]
        if len(u["trace"])<=t+1:
            assert k["reply"] is None and all((a,j) not in continuations for j in range(4))
            continue
        p=k["reply"]
        r=p["frame"]
        here=u["trace"][t+1]["at"]
        prior=u["trace"][t]
        assert (r["first"]["tick"],r["first"]["was"],r["first"]["tried"])==(t,o.was,a)
        assert r["first"]["x"]==s["x"] and r["current"]==here["x"] and r["base_action"]==here["action"]
        assert r["measured"]==[prior["made"],prior["heat"]-s["x"][1],int(prior["damaged"]),int(prior["missed"])]
        assert p["follow_result"]==u["result"]
        for j in range(4):
            if j==here["action"]:
                assert (a,j) not in continuations and p["alternatives"][j]==u["result"]
            else:
                v=continuations[a,j]
                assert v["trace"][:t+1]==u["trace"][:t+1] and v["trace"][t+1]["at"]["action"]==j
                assert v["result"]==p["alternatives"][j]


def actual_branches(row,old,n):
    o=row.opening
    reference=row.branches[o.was].ending
    results=[[],[],[]]
    chosen=[]
    for a,b in enumerate(row.branches):
        if b.reply is None:
            y0=yp=yu=b.ending
            following=(None,None)
        else:
            data=tuple(r.branches[a].reply for r in old if r.branches[a].reply is not None)
            assert all(r.root!=row.root for r in data)
            memory=Responses(data,n)
            f=b.reply.frame
            ap=memory.read("plan",f.first).action
            au=memory.read("live",f.first,f).action
            yp=b.ending if ap is None else b.reply.alternatives[ap]
            yu=b.ending if au is None else b.reply.alternatives[au]
            y0=b.ending
            following=(ap,au)
        for x,y in zip(results,(y0,yp,yu)):
            x.append(sign(y,reference))
        chosen.append(following)
    return normalize(dict(root=row.root,scores=results,selected=chosen))


def mechanisms(r,e,shared):
    o=r.opening
    base=r.branches[o.was].ending
    options=[(b.ending,) if b.reply is None else b.reply.alternatives for b in r.branches]
    can=lambda cell:any(relation(y,base)=="gain" for y in cell)
    only=any(relation(b.ending,base)=="gain" for b in r.branches)
    any_gain=any(map(can,options))
    shared["menu_honestly_observed"]+=1
    shared["first_branch_terminal_without_second"]+=sum(b.reply is None for b in r.branches)
    shared["gain_with_inherited_first_any_second"]+=can(options[o.tried])
    shared["gain_from_any_opening"]+=any_gain
    shared["gain_only_after_changing_inherited_first"]+=any_gain and not can(options[o.tried])
    shared["no_solo_gain_but_real_two_step_gain"]+=not only and any_gain
    shared["no_gain_even_with_best_hindsight"]+=not any_gain
    z=e["scores"]
    shared["root_excluded_policy_gain_when_solo_cannot"]+=not only and 1 in z[2]
    shared["root_excluded_gain_with_any_first"]+=1 in z[2]
    shared["root_excluded_actual_reply_changes_hypothesis"]+=sum(i!=j for i,j in e["selected"])


def decisions(e):
    a=e.get("decisions")
    if not a:
        return None,None
    p=a[0]
    if "chosen" not in p:
        return None,None
    t=p["tick"]
    assert p["kind"]=="opening" and p["action"]==e["trace"][t]["at"]["action"]
    assert p["chosen"]["tried"]==p["proposal"]["action"]
    if len(a)==1:
        assert len(e["trace"])==t+1
        return p,None
    assert len(a)==2
    q=a[1]
    f=q["frame"]
    step=e["trace"][t]
    assert q["kind"]=="response" and q["tick"]==t+1 and f["first"]==p["chosen"]
    assert e["trace"][t+1]["at"]["action"]==q["action"] and e["trace"][t+1]["at"]["x"]==f["current"]
    assert f["measured"]==[step["made"],step["heat"]-step["at"]["x"][1],int(step["damaged"]),int(step["missed"])]
    if not p["proposal"]["continue_"]:
        assert q["read"] is None and q["action"]==q["base"]
    elif p["proposal"]["tail"]=="plan":
        assert q["read"]==p["planned"]
    else:
        assert p["planned"] is None and q["read"] is not None
    return p,q


def inspect(job):
    s,i,source,prior,c,donor=job
    with gzip.open(HERE/"run1/data"/f"{s}.json.gz","rt",encoding="utf8") as f:
        z=json.load(f)
    assert (z["seed"],z["index"],z["source_seed"])==(s,i,prior["source_seed"])
    tape=Arena(z)
    trace=study(tape,s,i,source,prior,c,donor)
    assert normalize(trace)=={k:v for k,v in z.items() if k!="worlds"}
    assert not tape.ordered and all(not q for q in tape.by_root.values())
    held=defaultdict(dict)
    shared=Counter()
    groups={a:Counter() for a in c["arms"]}
    old,ones,twos,questions={},defaultdict(dict),defaultdict(dict),{}
    menus=[]
    selection=defaultdict(dict)
    examples={}
    for e in z["events"]:
        k,x=e["kind"],e.get("case")
        a=e.get("arm","shared")
        if k=="run":
            physical(e,z["worlds"][str(x)])
            name=e["role"]
            p,q=decisions(e)
            if p:
                assert set(p["proposal"]["origin"])<={r.root for r in menus}
            if q and q["read"]:
                assert set(q["read"]["nearest"])<={r.root for r in menus}
            if name.startswith("held"):
                held[x][a,name]=e,p,q
            else:
                for g in (groups.values() if a=="shared" else (groups[a],)):
                    g["learning_steps"]+=len(e["trace"])
                    if name.startswith("ordinary"):
                        for limit in c["step_landmarks"]:
                            g[f"both_within_{limit}"]+=e["result"]==3 and g["learning_steps"]<=limit
            if name=="ordinary_probe":
                old[x]=e
            elif name.startswith("single_"):
                ones[x][int(name.split("_")[1])]=e
            elif name.startswith("joint_"):
                _,b,j=name.split("_")
                twos[x][int(b),int(j)]=e
            elif name=="ordinary_after":
                groups[a]["deployed_second_change"]+=bool(q and q["action"]!=q["base"])
        elif k=="budget":
            budget=e
            shared["seen_opening"]+=len(e["roots"])
            shared["budget"]+=e["count"]
        elif k=="question":
            assert x in e["window"] and x in budget["roots"] and e["slot"]==len(menus)
            shared["priority_not_first_in_window"]+=x!=e["window"][0]
            questions[x]=e
        elif k=="obtained_menu":
            assert x in questions
            r=restore_menu(e["menu"])
            validate(e["menu"],old[x],ones[x],twos[x],r)
            proof=actual_branches(r,menus,c["neighbors"])
            assert proof==e["excluded_root_evidence"]
            mechanisms(r,proof,shared)
            shared["new_evidence_changes_other_reached"]+=bool(e["other_reached"])
            shared["changed_other_reads"]+=len(e["other_reached"])
            menus.append(r)
        elif k=="selection":
            phase,q=e["phase"],e["decision"]
            selection[a][phase]=q
            groups[a][phase+"_"+q["role"]]+=1
    assert len(menus)==budget["count"] and set(held).isdisjoint(old)
    for a,g in groups.items():
        g["retained_new"]=selection[a]["whole"]["role"]=="new" and selection[a]["recheck"]["role"]=="current"
    for x,items in held.items():
        first=items["shared","held_first"][0]
        incumbent=items["shared","held_incumbent"][0]
        shared["first_only_both"]+=first["result"]==3
        shared["incumbent_both"]+=incumbent["result"]==3
        for a,g in groups.items():
            p,u,v=items[a,"held_proposal"]
            live,settled_opening,w=items[a,"held_live"]
            g["draft_both"]+=p["result"]==3
            g["live_both"]+=live["result"]==3
            g["draft_vs_h_"+relation(p["result"],first["result"])]+=1
            if g["retained_new"]:
                assert p["trace"]==live["trace"]
                g["retained_second_edits"]+=bool(w and w["base"]!=w["action"])
            if u:
                assert first["trace"][:u["tick"]]==p["trace"][:u["tick"]]
                assert first["trace"][u["tick"]]["at"]["action"]==u["opening"]["tried"]
                g["different_first_from_inherited"]+=u["action"]!=u["opening"]["tried"]
                g["knows_when_to_use_terminal_only"]+=not u["proposal"]["continue_"]
                g["true_second_edit"]+=bool(v and v["base"]!=v["action"])
            else:
                assert p["trace"]==first["trace"]
            for b in c["arms"]:
                o,j,r=items[b,"held_proposal"]
                assert bool(u)==bool(j)
                if u:
                    assert u["opening"]==j["opening"]
                    different=u["action"]!=j["action"]
                    if different:
                        prefix=u["tick"]
                        assert p["trace"][:prefix]==o["trace"][:prefix]
                    elif v and r:
                        assert v["frame"]==r["frame"]
                        if {a,b}=={"direct_live","joint_live"}:
                            assert p["trace"]==o["trace"]
                    elif not different:
                        assert not v and not r
                    if different:
                        g["first_diff_"+b]+=1
                        end=relation(p["result"],o["result"])
                        g["first_diff_"+b+"_"+end]+=1
                        if end!="same":
                            key=a,b,end
                            candidate=dict(arm=a,other=b,relation=end,case=x,baseline_h=first["result"],
                                incumbent=incumbent["result"],actual=p["result"],compared=o["result"],
                                opening=u,chosen_response=v,other_opening=j,other_response=r,
                                retained=g["retained_new"],whole=selection[a]["whole"],recheck=selection[a]["recheck"])
                            if key not in examples or candidate["retained"]>examples[key]["retained"]:
                                examples[key]=candidate
                    elif v and r and v["action"]!=r["action"]:
                        g["same_first_second_diff_"+b]+=1
                g["live_vs_"+b+"_"+relation(live["result"],items[b,"held_live"][0]["result"])]+=1
    return dict(seed=s,index=i,source=z.get("source"),common=shared,arms=groups,
                examples=list(examples.values()),totals=z["totals"])


def main():
    out=HERE/"analysis2"
    out.mkdir()
    m=json.loads((HERE/"run1/start.json").read_bytes())
    end=json.loads((HERE/"run1/exit.json").read_bytes())
    c=m["contract"]
    assert end["code"]==end["parameter_updates"]==0 and end["unchanged"]
    assert all(digest(REPO/k)==v for k,v in m["inputs"].items())
    source,rows,catalog,_,_=snapshot(c)
    assert source==m["sources"] and rows==m["prior"]
    books={a:donor_book(catalog,a) for a in {r["ancestor"] for r in rows}}
    jobs=[(c["seed_start"]+i,i,source[r["source"]],r,c,books[r["ancestor"]]) for i,r in enumerate(rows)]
    assert {p.name for p in (HERE/"run1/data").iterdir()}=={f"{j[0]}.json.gz" for j in jobs}
    common,totals=Counter(),Counter()
    arms=defaultdict(Counter)
    outputs=[]
    with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
        for e in pool.map(inspect,jobs):
            totals.update(e.pop("totals"))
            common.update(e["common"])
            for k,v in e["arms"].items():
                arms[k].update(v)
            outputs.append(e)
            if len(outputs)%30==0:
                print(len(outputs),"lives audited",flush=True)
    assert totals==end["totals"]
    result=dict(lives=len(outputs),common=common,arms=arms,totals=totals)
    write(out/"summary.json",result)
    write(out/"per_life.json",outputs)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
