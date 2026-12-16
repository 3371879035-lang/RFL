"""Learn first choices from an honestly tested, achievable continuation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V302=HERE.parent/"live_response_policy_v302"
sys.path.insert(0,str(V302))
from run_302 import (LiveArena,V301,description as parent_description,digest,donor_book,enrolled,normalize,
                     roots,rr,tally,write)
from arena import Session
from rfl_live_response import Opening,Reply,Response,Responder,Responses,first_edit,measured_output
from rfl_option_opening import Branch,ConcreteTrial,Menu,OptionActor,Practice
from rfl_retention import select

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


class OpeningSession(Session):
    def __init__(self,spec,actor):
        super().__init__(spec,actor.anchor,None)
        self.actor=actor
        self.commit=None
        self.journal=[]

    def inspect(self):
        item=super().inspect()
        if item is None:
            return None
        at,job=item
        action,event=self.actor.decide(at.t,at.x,at.base,self.trace,self.commit)
        if event is not None:
            if event["kind"]=="opening":
                self.commit=event
            self.journal.append(event)
        return replace(at,action=action),job


class NewArena(LiveArena):
    def session(self,root,actor,override=None):
        if isinstance(actor,OptionActor):
            return OpeningSession(self.specs[root],actor)
        return super().session(root,actor,override)


def execute(arena,events,root,actor,role,arm="shared"):
    s=arena.session(root,actor)
    e=dict(kind="run",role=role,arm=arm,case=root,**asdict(s.finish()))
    if isinstance(actor,(OptionActor,Responder)):
        e["decisions"]=s.journal
    events.append(e)
    return e


def read_opening(z):
    return Opening(z["tick"],z["was"],z["tried"],tuple(z["x"]))


def read_reply(z):
    a=z["frame"]
    w=Response(read_opening(a["first"]),tuple(a["current"]),a["base_action"],tuple(a["measured"]))
    return Reply(z["root"],w,z["follow_result"],tuple(z["alternatives"]))


def restore_menu(z):
    options=tuple(Branch(b["ending"],read_reply(b["reply"]) if b["reply"] is not None else None) for b in z["branches"])
    return Menu(z["root"],read_opening(z["opening"]),options)


def snapshot(c):
    start=V302/"run1/start.json"
    end=V302/"run1/exit.json"
    audit=V302/"audit_launch1/exit.json"
    catalog=V301/"run1/start.json"
    m=json.loads(start.read_bytes())
    assert json.loads(end.read_bytes())["code"]==json.loads(audit.read_bytes())["code"]==0
    paths=[start,end,audit,catalog]
    previous=[]
    for i,h in enumerate(m["prior"]):
        s=m["contract"]["seed_start"]+i
        file=V302/"run1/data"/f"{s}.json.gz"
        paths.append(file)
        with gzip.open(file,"rt",encoding="utf8") as f:
            z=json.load(f)
        assert (z["seed"],z["index"],z["source"])==(s,i,h["source"])
        r=[]
        stages={}
        for e in z["events"]:
            if e["kind"]=="observed":
                r.append(e["reply"])
            elif e["kind"]=="selection" and e["arm"]=="live":
                stages[e["phase"]]=e["decision"]["role"]
                if e["phase"]=="recheck":
                    break
        previous.append(dict(source=h["source"],ancestor=h["ancestor"],source_seed=s,history=h,
                             responses=r,stages=stages,final=z["final"]["live"]))
    assert len(previous)==c["life_count"]
    return m["sources"],previous,json.loads(catalog.read_bytes())["prior"],paths,m["inputs"]


def original(source,row,c,donors):
    prior,h=enrolled(source,row["history"],c,donors)
    book=Responses(tuple(map(read_reply,row["responses"])),c["neighbors"])
    wrapped=Responder(h.anchor,h.moves,h,"live",book)
    first=dict(current=prior,first_only=h,new=wrapped)[row["stages"]["whole"]]
    incumbent=dict(current=first,incumbent=prior,first_only=h)[row["stages"]["recheck"]]
    assert normalize(parent_description(incumbent))==row["final"]
    return incumbent,h


def sample(arena,events,h,root,opening,known):
    t=opening.tick
    b=h.backbone
    results=[]
    for a in range(4):
        run=known if a==opening.tried else execute(arena,events,root,
                                     ConcreteTrial(b.anchor,b.moves,b,t,a,None),f"single_{a}")
        assert run["trace"][:t]==known["trace"][:t]
        assert run["trace"][t]["at"]["action"]==a and tuple(run["trace"][t]["at"]["x"])==opening.x
        end=run["result"]
        if len(run["trace"])<=t+1:
            results.append(Branch(end,None))
            continue
        current=rr(run).trace
        at=current[t+1].at
        frame=Response(Opening(t,opening.was,a,opening.x),tuple(at.x),at.action,measured_output(current[t]))
        band=[None]*4
        band[at.action]=end
        for second in range(4):
            if second!=at.action:
                later=execute(arena,events,root,ConcreteTrial(b.anchor,b.moves,b,t,a,second),f"joint_{a}_{second}")
                assert later["trace"][:t+1]==run["trace"][:t+1]
                assert later["trace"][t+1]["at"]["action"]==second
                band[second]=later["result"]
        results.append(Branch(end,Reply(root,frame,end,tuple(band))))
    return Menu(root,opening,tuple(results))


def learn(arena,events,h,seed,c):
    old,offers={},{}
    for x in roots(arena,810000,c["zones"],c["ordinary_each"]):
        r=execute(arena,events,x,h,"ordinary_probe")
        old[x]=r
        o=first_edit(h.backbone,rr(r).trace)
        if o:
            offers[x]=o
    remaining=list(offers)
    Random(seed*8257).shuffle(remaining)
    count=min(len(remaining),c["menus_each"])
    events.append(dict(kind="budget",roots=tuple(remaining),count=count))
    menu=[]
    state=Practice(menu,c["neighbors"])
    for i in range(count):
        options=remaining[:c["window"]]
        views={x:{a:state.propose(a,offers[x]) for a in c["arms"]} for x in options}
        def agreement(x):
            k,l=views[x]["joint_live"],views[x]["direct_live"]
            return k["action"]!=l["action"],k["continue_"]!=l["continue_"]
        x=options[0] if i<c["preallocated"] else max(options,key=agreement)
        events.append(dict(kind="question",case=x,slot=i,window=options,opening=asdict(offers[x]),before=views[x]))
        remaining.remove(x)
        m=sample(arena,events,h,x,offers[x],old[x])
        menu.append(m)
        state=Practice(menu,c["neighbors"])
        evidence=state.evidence[-1]
        changes={}
        for y in options:
            if y==x:
                continue
            v=state.propose("joint_live",offers[y])
            p=views[y]["joint_live"]
            if (p["action"],p["continue_"])!=(v["action"],v["continue_"]):
                changes[y]=dict(old=(p["action"],p["continue_"]),new=(v["action"],v["continue_"]))
        events.append(dict(kind="obtained_menu",case=x,menu=asdict(m),
                           excluded_root_evidence=asdict(evidence),other_reached=changes))
    assert len(menu)==count
    return state


def describe(p):
    if isinstance(p,OptionActor):
        return dict(kind="option_aware",mode=p.mode,first=parent_description(p.first),
                    actual_roots=tuple(m.root for m in p.book.menus))
    return parent_description(p)


def whole(arena,events,arm,roles,cases,seed,phase):
    actors={}
    for key,p in roles.items():
        if p not in actors.values():
            actors[key]=p
    events.append(dict(kind="programs",phase=phase,arm=arm,options={k:describe(v) for k,v in actors.items()}))
    profiles,steps={k:[] for k in actors},{k:0 for k in actors}
    for x in cases:
        for k,p in actors.items():
            y=execute(arena,events,x,p,phase+"_"+k,arm)
            profiles[k].append(y["result"])
            steps[k]+=len(y["trace"])
    priority=list(actors)
    Random(seed*7043+len(phase)).shuffle(priority)
    decision=select({k:tuple(y) for k,y in profiles.items()},steps,tuple(priority))
    events.append(dict(kind="selection",phase=phase,arm=arm,decision=decision))
    return actors[decision["role"]]


def study(arena,seed,i,source,row,c,donor):
    incumbent,h=original(source,row,c,donor)
    events=[]
    book=learn(arena,events,h,seed,c)
    panel=roots(arena,820000,c["zones"],c["whole_each"])
    future=roots(arena,830000,c["zones"],c["future_each"])
    again=roots(arena,840000,c["zones"],c["recheck_each"])
    held=roots(arena,850000,c["zones"],c["held_each"])
    variants={a:OptionActor(h.anchor,h.moves,h,a,book) for a in c["arms"]}
    final={}
    for a,p in variants.items():
        q=whole(arena,events,a,dict(current=incumbent,first_only=h,new=p),panel,seed,"whole")
        for x in future:
            execute(arena,events,x,q,"ordinary_after",a)
        final[a]=whole(arena,events,a,dict(current=q,incumbent=incumbent,first_only=h),again,seed,"recheck")
    for x in held:
        execute(arena,events,x,h,"held_first")
        execute(arena,events,x,incumbent,"held_incumbent")
        for a,p in variants.items():
            execute(arena,events,x,p,"held_proposal",a)
            execute(arena,events,x,final[a],"held_live",a)
    return dict(seed=seed,index=i,source=row["source"],source_seed=row["source_seed"],
                events=events,final={a:describe(p) for a,p in final.items()},totals=tally(events))


def life(job):
    i,s,src,old,donors=job
    arena=NewArena(s)
    r=study(arena,s,i,src,old,C,donors)
    r["worlds"]=arena.archive()
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",compresslevel=3,encoding="utf8") as f:
            json.dump(r,f,separators=(",",":"),allow_nan=False)
    return r["totals"]


def main():
    OUT.mkdir()
    now,code=time.perf_counter(),1
    pins={}
    total=Counter()
    try:
        (OUT/"data").mkdir()
        source,prior,catalog,paths,oldpins=snapshot(C)
        paths.extend(HERE/n for n in ("contract.json","MODEL.md","run_303.py","test_303.py"))
        paths.append(REPO/"src/rfl_option_opening/__init__.py")
        pins={p:digest(REPO/p) for p in oldpins}
        assert pins==oldpins
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        donors={a:donor_book(catalog,a) for a in {r["ancestor"] for r in prior}}
        jobs=[(i,C["seed_start"]+i,source[r["source"]],r,donors[r["ancestor"]]) for i,r in enumerate(prior)]
        write(OUT/"start.json",dict(contract=C,sources=source,prior=prior,inputs=pins,
                                  utc=datetime.now(timezone.utc).isoformat()))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for (_,seed,_,_,_),q in zip(jobs,pool.map(life,jobs),strict=True):
                total.update(q)
                print(seed,q["executions"],q["steps"],flush=True)
        assert total["steps"]<=C["max_physical_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=total,parameter_updates=0,
                   unchanged=bool(pins) and all(digest(REPO/k)==v for k,v in pins.items()),
                   elapsed=time.perf_counter()-now,utc=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    main()
