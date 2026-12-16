"""One absent legal action at every pre-existing held offer; zero training."""
import csv,gzip,json,sys,time,traceback
from pathlib import Path
from dataclasses import asdict
from collections import Counter
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from read333 import q,physical,divergence,val
O=HERE/"run2"
def main():
    O.mkdir()
    paths=[HERE/"contract.json",HERE/"completion_scope.json",HERE/"remaining_action.py",HERE/"run1/start.json",HERE/"run1/failure.txt",HERE/"run1/exit.json",HERE/"run1/new_paths.jsonl.gz",Path(__file__),q.HERE/"run333.py",q.O/"start.json",q.O/"analysis.json",
           *(q.O/f"{i}.jsonl.gz" for i in range(8))]
    pins={str(p.relative_to(q.REPO)):q.v.digest(p) for p in paths}
    assert q.read(q.O/"analysis.json")["basis"]["eligible"]==323
    q.save(O/"start.json",dict(utc=q.utc(),inputs=pins))
    t0=time.monotonic();ok=False;c=Counter();lives=[];rows=[];examples={}
    try:
        with gzip.open(HERE/"run1/new_paths.jsonl.gz","rt",encoding="utf8") as f: retained=[json.loads(t) for t in f]
        assert len(retained)==1 and len(retained[0]["trace"])==14
        first={(e["life"],e["root"]):e for e in retained}
        jobs=q.all_jobs()
        with gzip.open(O/"new_paths.jsonl.gz","xt",encoding="utf8",compresslevel=2) as raw:
            for i in range(8):
                ps,plan,token,act,_,parent=q.restore(jobs[i])
                with gzip.open(q.O/f"{i}.jsonl.gz","rt",encoding="utf8") as f:E=[json.loads(t) for t in f]
                origin=E[0];assert (origin["life"],origin["token"],origin["parent"])==(i,token,parent)
                arena=q.v.ChangingArena(origin["seed"]);arena.set_world(origin["world"])
                for k,(off,n) in q.C["banks"].items():
                    assert set(q.v.roots(arena,off,q.C["zones"],n))==set(origin["banks"][k])
                offers={e["root"]:e for e in E if e["event"]=="offer" and e["phase"]=="held"}
                path={(e["root"],e["arm"],e["tag"]):e for e in E if e["event"]=="path" and e["phase"]=="held"}
                known={e["root"]:e for e in E if e["event"]=="outcomes" and e["phase"]=="held"}
                cnt=Counter()
                for r in origin["banks"]["held"]:
                    if r not in offers:continue
                    x=offers[r];at=x["t"];b=x["b"];j,=set(range(4))-{b,*x["actions"]}
                    base=path[r,"shared","base"];z=base["Z"];mask=x["visible"][-1]
                    key,prior=None,None
                    for m in (*q.A,"prior"):
                        for tag in (("policy","installed") if m!="prior" else ("policy",)):
                            rr=path[r,m,tag]
                            got=[u[:3] for u in rr["judgments"] if u[1]!=u[2]]
                            if got==[[at,b,j]]:
                                assert divergence(base,rr)==(at,b,j)
                                if prior is None:key,prior=(m,tag),rr
                                else:assert prior["trace"]==rr["trace"] and prior["Z"]==rr["Z"]
                    if (i,r) in first:
                        assert prior is None
                        tr=first[i,r];assert (tr["t"],tr["action"])==(at,j)
                        cnt.update(from_partial=1,from_partial_steps=len(tr["trace"]));source_tag="first_capture"
                    elif prior is None:
                        run=q.v.execute(arena,[],r,ps,plan.add(q.v.Layer("fixed",at=at,action=j)),act,"third_only")
                        wire=json.dumps(dict(life=i,root=r,t=at,action=j,Z=run["result"],trace=run["trace"]),separators=(",",":"))
                        raw.write(wire+"\n");tr=json.loads(wire);source_tag="new"
                        cnt.update(new_rollouts=1,new_steps=len(tr["trace"]))
                    else:
                        tr=prior;cnt["reused_complete_path"]+=1;source_tag="/".join(key)
                    physical(dict(trace=tr["trace"],result=tr["Z"]),asdict(arena.specs[r]))
                    assert divergence(base,tr)==(at,b,j)
                    y=[known[r]["Ys"][str(a)] for a in (0,1)]+[tr["Z"]]
                    assert all((v&~mask)==0 for v in [z,*y])
                    d=[val(n,z) for n in y];top=int(1 in d[:2]);full=int(1 in d)
                    cnt["eligible"]+=1;cnt["already_both"]+=z==3;cnt["incomplete"]+=z!=3
                    cnt["any_top2"]+=top;cnt["third_itself_gains"]+=d[2]==1
                    cnt["only_third"]+=full-top;cnt["any_of_three"]+=full
                    cnt["incomplete_no_single"]+=bool(z!=3 and not full)
                    cnt["incomplete_missing_goal_already_unavailable"]+=bool(z!=3 and mask==z)
                    cnt["incomplete_missing_still_live_no_single"]+=bool(z!=3 and mask!=z and not full)
                    cnt["new_goal_if_trades_allowed_but_no_lossless_gain"]+=bool(not full and any(v&~z for v in y))
                    rows.append([i,r,at,mask,b,z,*sum(([a,o] for a,o in zip([*x["actions"],j],y)),[]),
                                 source_tag])
                    ex=dict(life=i,root=r,t=at,mask=mask,original=z,actions=[*x["actions"],j],outcomes=y)
                    if full>top:examples.setdefault("only_third",ex)
                    if z!=3 and mask!=z and not full:examples.setdefault("none_at_this_time",ex)
                lives.append(dict(life=i,**cnt));c.update(cnt)
        assert c["eligible"]==323 and c["any_top2"]==28 and c["incomplete"]==244
        assert c["from_partial"]==1 and c["from_partial_steps"]==14
        assert c["eligible"]==c["new_rollouts"]+c["reused_complete_path"]+c["from_partial"] and c["new_steps"]+14<=4522
        assert c["incomplete_no_single"]==c["incomplete_missing_goal_already_unavailable"]+c["incomplete_missing_still_live_no_single"]
        assert all(q.v.digest(q.REPO/p)==sha for p,sha in pins.items())
        q.save(O/"result.json",dict(post_hoc=True,training=0,counts=c,lives=lives,examples=examples))
        with (O/"sites.csv").open("x",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(("life","root","t","mask","base_action","base_goals","first_action","first_goals","second_action","second_goals","third_action","third_goals","third_source"));w.writerows(rows)
        print(dict(c));ok=True
    except Exception:
        (O/"failure.txt").write_text(traceback.format_exc(),encoding="utf8");raise
    finally:q.save(O/"exit.json",dict(complete=ok,seconds=time.monotonic()-t0,utc=q.utc(),counts=c))
if __name__=="__main__":main()
