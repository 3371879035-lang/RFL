"""Stored-only independent verification of learning to move from actual path receipts."""
from collections import Counter,defaultdict
from heapq import heappop,heappush
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import gzip,hashlib,json

from run import C,A,T,read,restore,origins,canon
from reach import V274,Target,receive,nested,plan
from boundary import dlt,preference
from route_feedback import Context

HERE=Path(__file__).resolve().parent;H=C["horizon"]
s=spec_from_file_location("v274_trace_semantics_for_reach",V274/"audit.py")
V=module_from_spec(s);s.loader.exec_module(V)
R=V.R;outcome=V.paired;interpret=V.read_policy


def load(p):return json.loads(p.read_bytes())


def verify(z,source,parent_archive,totals,role,cmp,held,cases):
    a={};live={}
    for m in A:
        a[m],h,live[m]=restore(source,z["source_round"],parent_archive)
    default,proposal=a[T].policy(h[1]),a[T].policy(h)
    assert canon(h)==z["initial_h"] and canon(a[T].pair)==z["fixed_pair"]
    n=Counter(lives=1);seen=set();route={m:defaultdict(dict) for m in A}

    def capture(data,k,region):
        raw=[r for key in ("ordinary","searches") for r in data[key]]
        keys={r["id"] for r in raw}
        assert len(keys)==len(raw) and not keys&seen;seen.update(keys)
        for r in raw:
            b,p,x=r["prefix"],r["alternatives"],r["point"]
            assert r["at"]==len(b) and r["steps"]==len(b)+len(p)-int(bool(x and p))
            assert r["map"] in (range(90109,90113) if region=="shift" else range(90101,90109))
            if x:
                assert not r["complete"] and x["atoms"][130]==r["at"] and x["atoms"][10:]==R.values(x["public"])
                assert R.applies(source["original_rule"],x["atoms"])
                if p:assert p[-1]==b[-1]
            if r["complete"]:R.physical(b,H)
        n[k+"_prefix_steps"]+=sum(r["steps"] for r in raw)
        return {r["id"]:r for r in raw}

    def check(raw,row,p):
        x=raw["point"]
        actual=interpret(p.state(),x["atoms"]) if x else None
        assert (plan(row["chosen"]) if row["chosen"] is not None else None)==actual
        trace=raw["prefix"]+row["suffix"];R.physical(trace,H)
        assert row["actor"]==p.id and row["steps"]==len(row["suffix"])
        assert row["req"]==[not trace[-1][-2],any(e[3] for e in trace)]
        parts={}
        for r in row["triggers"]:
            if r["explicit"]:assert r["t"]==0 and tuple(r["word"])==actual[0]
            else:assert r["t"]>=20 and actual[1] and r["word"]==source["macro"]
            parts.update({r["t"]+i:a for i,a in enumerate(r["word"]) if r["t"]+i<row["steps"]})
        assert parts=={i:a for i,a,_ in row["slots"]}
        assert all(row["suffix"][j][0]==(b%8+a%8)%8+8*(a//8) for j,a,b in row["slots"])

    def play(k,raw,played,progs):
        for t in played:
            assert set(t["results"])==set(progs)
            for m,v in t["results"].items():check(raw[t["task"]],v,progs[m])
        tasks=[r for t in played for r in t["results"].values()]
        n.update({k+"_tasks":len(played),k+"_runs":len(tasks),k+"_suffix_steps":sum(r["steps"] for r in tasks)})

    def search(s,roots,goal,rank):
        table=s["nodes"];queue=[];hits=[]
        assert s["steps"]==len(s["edges"])<=C["edge_budget"]
        assert len(roots)==s["roots"] and len(table)==len(roots)+len(s["edges"])
        def append(k,depth):
            z=table[k];r=z["raw"];x=z["reading"]
            assert z["index"]==k and z["depth"]==depth and z["priority"]==round(rank(x),12)
            wanted=bool(goal(r))
            assert z["goal"]==wanted
            if wanted:hits.append(k)
            elif depth<C["depth"] and not r["complete"]:
                assert len(z["moves"])>0
            if wanted or depth==C["depth"] or r["complete"]:assert not z["moves"]
            moves=z["moves"];assert moves==sorted(set(moves)) and all(0<=a<8 for a in moves)
            if r["point"]:
                pt=r["point"];assert x==pt["atoms"] and x[130]==r["at"]
                assert x[10:]==R.values(pt["public"]) and R.applies(source["original_rule"],x)
            for j,a in enumerate(moves):heappush(queue,(z["priority"],depth,k,j,a))
        for k,r in enumerate(roots):
            assert table[k]["raw"]==r
            append(k,0)
        for j,r in enumerate(s["edges"]):
            g,d,k,o,a=heappop(queue);child=len(roots)+j
            assert r==dict(parent=k,child=child,action=a)
            x,y=table[k]["raw"],table[child]["raw"]
            assert y["id"]==f"edge/{j}" and not x["complete"] and y["map"]==x["map"] and y["phase"]==x["phase"]
            assert y["at"]==len(y["prefix"])==x["at"]+1 and y["prefix"][:-1]==x["prefix"]
            last=y["prefix"][-1];assert last[0]==a and y["complete"]==(y["at"]>=H or bool(last[-1] or last[-2]))
            append(child,d+1)
        assert hits==s["hit"]
        assert len(s["edges"])==C["edge_budget"] or not queue
        return [q["raw"] for q in table],[table[i]["raw"] for i in hits]

    def interleaved(s,answers,roots,agent,target,book,active,e,st):
        tab=s["nodes"];ns=len(roots);pending=[];opened=Counter();spent=Counter();tried=set();reprec={}
        assert s["roots"]==ns and len(tab)==ns+len(s["edges"])
        assert s["steps"]==len(s["edges"])<=C["edge_budget"]
        ctx=Context(target);hits=[];p=0
        def enter(k,ridx,d):
            q=tab[k];node=q["raw"];x=q["reading"]
            assert q["index"]==k and q["depth"]==d and q["root"]==ridx
            assert target(node)==q["goal"] and canon(ctx(x))==q["context"]
            assert q["distance"]==target.dist(x)
            if q["goal"]:
                opened[ridx]+=1
                hits.append(k)
            moves=q["moves"];assert moves==sorted(set(moves)) and all(0<=a<8 for a in moves)
            if q["goal"] or d==C["depth"] or node["complete"]:assert not moves
            else:assert moves
            if node["point"]:
                pt=node["point"]
                assert x==pt["atoms"] and x[130]==node["at"]
                assert x[10:]==R.values(pt["public"]) and R.applies(source["original_rule"],x)
            pending.extend((k,a) for a in moves)
        for k,r in enumerate(roots):
            assert tab[k]["raw"]==r
            enter(k,k,0)

        def score(i,a):
            t=tab[i];r=t["root"]
            hist=book.get((tuple(t["context"]),a),{})
            p=(1+sum(h/n for h,n in hist.values()))/(2+len(hist))
            w=1+spent[r]+int(opened[r]>0)
            d=1+t["distance"]
            return p,len(hist),w-1,-round(p/d/w,12),-round(.5/d/w,12)

        cursor=0;qidx=0
        for j in range(C["max_pairs"]):
            edge_cap=C["edge_budget"]*(j+1)//C["max_pairs"]
            while pending and cursor<edge_cap:
                def tie(k,b):return tab[k]["depth"],k,b
                geo=min(pending,key=lambda z:(round(tab[z[0]]["distance"],12),*tie(*z)))
                if active:
                    scores={x:score(*x) for x in pending}
                    i,b=min(pending,key=lambda z:(scores[z][3],*tie(*z)))
                    omit=min(pending,key=lambda z:(scores[z][4],*tie(*z)))
                else:
                    i,b=geo;omit=geo
                pr,used,attention,_,_=score(i,b)
                chosen=s["edges"][cursor];k=ns+cursor
                assert chosen==canon(dict(parent=i,child=k,action=b,geometry_choice=geo,without_arrival_memory=omit,
                                          p=pr,source_roots=used,distance=(1+tab[i]["distance"])-1,attention=attention))
                p0=tab[i];p1=tab[k];u,v=p0["raw"],p1["raw"]
                assert v["id"]==f"edge/{cursor}" and not u["complete"]
                assert v["map"]==u["map"] and v["phase"]==u["phase"]
                assert v["at"]==len(v["prefix"])==u["at"]+1 and v["prefix"][:-1]==u["prefix"]
                last=v["prefix"][-1]
                assert last[0]==b and v["complete"]==(v["at"]>=H or bool(last[-1] or last[-2]))
                st.update(changed_from_geometry=int((i,b)!=geo),
                          changes_due_to_arrival_memory=int((i,b)!=omit),
                          chosen_with_paid_precedent=int(used>0),
                          after_answer_route_changes_due_to_memory=int(qidx>0 and (i,b)!=omit))
                if active and (i,b)!=omit and "example_route" not in reprec:
                    reprec["example_route"]=dict(edge=chosen,root=roots[p0["root"]]["id"],
                                                  prior_observed_roots=used)
                pending.remove((i,b))
                enter(k,p0["root"],p0["depth"]+1)
                record=book[tuple(p0["context"]),b];origin=(e,roots[p0["root"]]["id"])
                h,n=record.get(origin,(0,0))
                record[origin]=(h+int(p1["goal"]),n+1)
                cursor+=1
            ready=[q for q in tab[:ns+cursor] if q["index"] not in tried and agent.relevant(q["raw"])]
            if not ready:continue
            ready=[q for q in ready if q["goal"]] or ready
            z=answers[qidx];qidx+=1
            raw=[q["raw"] for q in ready];i,p=agent.ask(raw,True)
            node=ready[i];k=node["index"];f=node["raw"]
            assert canon(p)==z["information"] and [q["id"] for q in raw]==z["ready"]
            assert (z["index"],z["block"],z["paid_at_question"],z["root"],z["id"])==(k,j,cursor,node["root"],f["id"])
            assert z["target"]==node["goal"]
            for r,q in zip(z["played"],(agent.D,agent.O),strict=True):check(f,r,q)
            fact,opening=receive(agent,f'practice/{e}/{f["id"]}',e,f,[y["req"] for y in z["played"]])
            assert canon(fact)==z["fact"] and canon(opening)==z["opened"]
            tried.add(k);spent[node["root"]]+=1
            if node["goal"]:opened[node["root"]]-=1
        assert qidx==len(answers) and cursor==len(s["edges"]) and s["hit"]==hits
        roots_hit={tab[i]["root"] for i in hits if i>=ns}
        used_roots={z["root"] for z in answers if z["target"] and z["id"].startswith("edge/")}
        st.update(found_new_nodes=len([i for i in hits if i>=ns]),found_new_roots=len(roots_hit),
                  found_new_rounds=int(bool(roots_hit)),used_new_roots=len(used_roots),
                  used_new_target_pairs=sum(z["target"] and z["id"].startswith("edge/") for z in answers),
                  used_all_target_pairs=sum(z["target"] for z in answers),
                  used_directional_target_pairs=sum(z["target"] and z["fact"]["y"]!=1 for z in answers),
                  actual_questions=len(answers))
        return reprec

    for i,c in enumerate(z["life"]):
        e=z["source_round"]+1+i;ph=c["layout"]
        assert c["cycle"]==i and e==c["epoch"] and c["before"]==canon({m:p.state() for m,p in live.items()})
        n["cycles"]+=1
        base=capture(c["capture"],"practice",ph);roots=[r for r in c["capture"]["searches"] if r["point"]]
        updated={}
        for m in A:
            agent=a[m];target=Target(agent,default,proposal,agent.rows);st=role[m]
            r=c["practice"][m];s=r["search"]
            diag=interleaved(s,r["feedback"],roots,agent,target,route[m],m==T,e,st)
            h2,kind=agent.draft(e);updated[m]=agent.policy(h2)
            assert c["draft"][m]==canon(dict(rule=h2,kind=kind,policy=updated[m].state()))
            st.update(nominated_new_structure=int(kind=="local evidence" and h2!=h),
                      nominally_changed_from_seed=int(updated[m].id!=proposal.id))
            n.update({m+"_reach_steps":s["steps"],m+"_practice_pairs":len(r["feedback"]),
                      m+"_practice_steps":sum(q["steps"] for p in r["feedback"] for q in p["played"])})
            if diag or any(x["target"] for x in r["feedback"]):
                cases.append(dict(seed=z["seed"],source=z["source_v274"],cycle=i,method=m,
                    **diag,feedback=[dict(task=x["id"],root=x["root"],target=x["target"],delta=x["fact"]["delta"])
                     for x in r["feedback"]],chosen_new=canon(h2),original_scope=canon(h),kind=kind))

        altered=[m for m in A if updated[m].id!=live[m].id]
        relative={m:a[m].policy(c["draft"][m]["rule"][1]) if c["draft"][m]["rule"] and nested(c["draft"][m]["rule"]) else live[m] for m in A}
        aims={m:Target(a[m],relative[m],updated[m],a[m].rows) for m in A}
        v=c["validation"];vc=capture(v["capture"],"confirmation",ph);fo=[r for r in v["capture"]["searches"] if r["point"]]
        assert bool(v["search"])==bool(altered)
        if altered:
            pool,got=search(v["search"],fo,lambda r:any(aims[m](r) for m in altered),
                            lambda x:min(aims[m].dist(x) for m in altered))
        else:
            pool,got=fo,[]
        n["confirmation_explore_steps"]+=v["search"]["steps"] if v["search"] else 0
        f={}
        for m in altered:
            for x in [q for q in got if aims[m](q)][:2]:f[x["id"]]=x
        for x in pool:
            if len(f)>=C["max_focus"]:break
            if a[T].relevant(x):f.setdefault(x["id"],x)
        vc.update(f);want=[x["id"] for x in v["capture"]["ordinary"]]+list(f)
        assert [x["task"] for x in v["actual"]]==want
        p={m+"/current":live[m] for m in A};p.update(original_hypothesis=proposal,original_parent=default)
        for m in altered:
            p[m+"/candidate"]=updated[m]
            if relative[m].id!=live[m].id:p[m+"/parent"]=relative[m]
        play("confirmation",vc,v["actual"],p)
        keep={}
        for m in A:
            cur=m+"/current";cand=m+("/candidate" if m in altered else "/current")
            ref=m+("/parent" if m+"/parent" in p else "/current")
            changes=[];observed=[];diff=0
            for q in v["actual"]:
                x=q["results"];raw=vc[q["task"]];u=x[cur];v0=x[cand]
                outcome(cmp[m],x["original_hypothesis"],v0)
                if m not in altered:continue
                change=dlt(u["req"],v0["req"]);changes+=change
                if aims[m](raw):
                    diff+=1
                    outcome(cmp[m+"_against_own_parent_in_region"],x[ref],v0)
                if a[m].relevant(raw):
                    y,z1=plan(u["chosen"]),plan(v0["chosen"])
                    if (y,z1) in (a[m].pair,a[m].pair[::-1]):
                        vals=[u["req"],v0["req"]] if (y,z1)==a[m].pair else [v0["req"],u["req"]]
                        r,o=receive(a[m],f'validation/{e}/{raw["id"]}',e,raw,vals)
                        observed.append(dict(fact=r,opened=o))
            assert canon(observed)==v["feedback"][m]
            keep[m]=m in altered and 1 in changes and -1 not in changes
            role[m].update(validation_edits=int(m in altered),validation_activated_change=diff,
                rounds_validation_acted_differently=int(bool(diff)),kept=int(keep[m]),
                kept_local=int(keep[m] and c["draft"][m]["kind"]=="local evidence"),
                kept_not_seed_local=int(keep[m] and c["draft"][m]["kind"]=="local evidence" and updated[m].id!=proposal.id))
            if keep[m]:live[m]=updated[m]
        assert keep==c["kept"] and c["after"]==canon({m:p.state() for m,p in live.items()})

    for region,v in z["held"].items():
        f=capture(v["capture"],"held",region)
        assert [q["task"] for q in v["played"]]==[r["id"] for r in v["capture"]["ordinary"]]+[r["id"] for r in v["capture"]["searches"] if r["point"]]
        play("held",f,v["played"],{**live,"original_hypothesis":proposal,"original_parent":default})
        ordinary={r["id"] for r in v["capture"]["ordinary"]}
        for q in v["played"]:
            x=q["results"];tag=region+("_ordinary" if q["task"] in ordinary else "_focal")
            for m in A:outcome(held[tag][m],x["original_parent"],x[m])
            outcome(held[tag]["feedback_vs_geometry"],x[A[0]],x[T])
    assert z["final"]==canon({m:p.state() for m,p in live.items()})
    return n


def main():
    p=HERE/"run1";q=load(p/"start.json");s=load(p/"native.json")
    assert s["exit"]==s["optimizer_steps"]==0 and s["inputs"]==len(q["pins"])
    for f,h in q["pins"].items():
        with Path(f).open("rb") as b:assert hashlib.file_digest(b,"sha256").hexdigest()==h
    orig={(a["seed"],a["cycle"]):a for a in origins()}
    parent=[read(Path(r[0])) for r in q["cohort"]]
    total=Counter();r={m:Counter() for m in A};cmp=defaultdict(Counter);held=defaultdict(lambda:defaultdict(Counter));cases=[]
    for ix,(i,t,j) in enumerate(q["queue"],1):
        seed=C["seed_start"]+10*i+j;z=read(p/"data"/f"{seed}.json.gz");src=parent[i]
        assert (z["seed"],z["case_index"],z["source_round"],z["rep"],z["source_v274"])==(seed,i,t,j,src["seed"])
        old=src["origin"];start=orig[old["seed"],old["cycle"]]
        total.update(verify(z,start,src,total,r,cmp,held,cases))
        if ix%4==0:print(ix,"actual reach histories reviewed",flush=True)
    assert dict(total)==s["counts"] and sum(v for k,v in total.items() if k.endswith("_steps"))==s["steps"]
    o=HERE/"analysis1";o.mkdir()
    report=dict(native=s,roles=r,confirmation=cmp,held=held)
    for k,v in (("summary",report),("cases",cases)):
        with (o/(k+".json")).open("x",encoding="utf8") as b:json.dump(v,b,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
