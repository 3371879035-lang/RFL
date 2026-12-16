"""Ask where competing scope explanations disagree, then test the whole behavior."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from pathlib import Path
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V318=HERE.parent/"late_action_generation_v318"
sys.path.insert(0,str(V318))
from run_318 import (C as C318,Drive,Layer,Reader,Choice,ACT,WAIT,ChangingArena,H,
                     batch,compare_new,digest,effect,execute,fit,jobs as old_jobs,
                     marks18,normalize,read,recover as old_recover,roots,rr,select,tested,write)
from rfl_disagreement_scope_v319 import ScopeReader,question


C=json.loads((HERE/"contract.json").read_bytes())
ARMS=("active","coverage")
MODES=("nearest","coverage","active")
OUT=HERE/"run1"


def recover(i,*args):
    ps,base,token,proposals,book,_,source=old_recover(i,*args)
    d=read(V318/"run1/data"/f"{C318['seed_start']+i}.json.gz")
    assert d["initial"]==token and d["source_seed"]==source
    start=[effect(q,q.frame[10]) for q in book.values()]
    laws={m:list(start) for m in ("generate","coverage")}
    for e in d["events"]:
        k=e["kind"]
        role=e.get("role","")
        if k=="cycle":
            assert e["current"]==token
            depth=len(base.layers)
            real={}
        elif role=="dev_base":
            real[e["case"]]=[e]
        elif role=="dev_old":
            r=e["case"]
            real[r].append(e)
            p=tested(real[r][0],e,depth)
            if p:
                q,act=p
                book[q.key]=q
                for m in laws:
                    laws[m].append(effect(q,act))
        elif k=="question":
            q=book[e["case"]["root"],1]
            assert normalize(asdict(q))==e["case"]
            actions=e["actions"]
            measured={}
        elif role.startswith("test_"):
            a=tested(real[q.root][0],e,depth)[1]
            b,f=real[q.root]
            measured[a]=compare_new(b,f,e,depth,a,q)[0]
        elif k=="answer":
            assert e["facts"]=={m:normalize(asdict(measured[b])) for m,b in actions.items()}
            for m in laws:
                laws[m].append(measured[actions[m]])
        elif k=="freeze":
            readers={m:Reader(v,C318["neighbors"]) for m,v in laws.items()}
            assert e["counts"]=={m:len(r.rows) for m,r in readers.items()}
            readers["old"]=None
            late=Choice(**e["old"])
        elif k=="drafts":
            plans=e["plans"]
            assert plans["current"]==base.spec()
        elif k=="adopt":
            m=e["decision"]["role"]
            if m!="current":
                base=base.add(Layer(Choice(**plans[m]["layers"][-1]["entry"]),late,readers[m]))
                assert base.spec()==plans[m]
                book={}
                laws={m:[] for m in laws}
            token=e["chosen"]
    assert token==d["final"]
    row=next(r for r in reversed(d["events"]) if r.get("role")=="held_installed")
    reader=Drive(ps,base,proposals)
    trace=rr(row).trace
    assert all(reader.act(j,x.at.x,x.at.base,trace[:j])==x.at.action for j,x in enumerate(trace))
    assert normalize(reader.route)==row["route"]
    support=ScopeReader(r for seq in laws.values() for r in seq).rows
    return ps,base,token,proposals,book,support,d["seed"]


def banks(arena,w,c):
    return tuple(roots(arena,root+1000*w,c["zones"],c[k]) for root,k in
                 ((5520000,"development_each"),(5620000,"practice_each"),
                  (5720000,"panel_each"),(5820000,"held_each")))


def freeze(models,book,c):
    old,info=fit(book.values(),"feedback",c)
    readers={m:ScopeReader(models[m].rows) for m in ARMS}
    readers["nearest"]=Reader(models["active"].rows,c["neighbors"])
    return old,info,readers


def fit_entry(old,waiting):
    return replace(old,results=(*old.results[:2],waiting["result"]))


def study(arena,ps,installed,initial,proposals,book,support,c,seed):
    anchor,token=installed,initial
    events=[]
    models={m:ScopeReader(support) for m in ARMS}
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        dev,practice,panel,held=banks(arena,w,c)
        events.append(dict(kind="cycle",wave=w,world=world,token=token,prior=len(book),
                           dev=dev,practice=practice,panel=panel,held=held))
        depth=len(installed.layers)
        early,second=installed.script(0),installed.script(1)
        actual,pool={},{}
        for r in dev:
            a=execute(arena,events,r,ps,installed,proposals,"dev_base")
            f=execute(arena,events,r,ps,second,proposals,"dev_old")
            actual[r]=a,f
            if (p:=tested(a,f,depth)) is not None:
                q,b=p
                assert q.slot==1 and q.frame[10]==b
                book[q.key]=q
                for m in ARMS:
                    models[m].add(effect(q,b))
                if q.possible():
                    pool[r]=q
        for j in range(min(len(pool),c["seed_questions"])):
            q,b,z=question(models["coverage"],pool.values(),seed+100*w+j,False)
            events.append(dict(kind="seed_question",case=asdict(q),action=b,read=asdict(z)))
            y=execute(arena,events,q.root,ps,installed.script(1,b),proposals,"seed_trial")
            a,f=actual[q.root]
            v=compare_new(a,f,y,depth,b,q)[0]
            for m in ARMS:
                models[m].add(v)
            del pool[q.root]
            events.append(dict(kind="seed_answer",fact=asdict(v)))
        remaining={m:dict(pool) for m in ARMS}
        measured={}
        for j in range(min(len(pool),c["questions"])):
            for m in ARMS:
                obj=models[m]
                q,b,before=question(obj,remaining[m].values(),seed+100*w+30+j,m=="active")
                k=q.root,b
                first=k not in measured
                events.append(dict(kind="question",arm=m,case=asdict(q),action=b,read=asdict(before),first=first))
                if first:
                    y=execute(arena,events,q.root,ps,installed.script(1,b),proposals,"query_"+m)
                    a,f=actual[q.root]
                    measured[k]=compare_new(a,f,y,depth,b,q)[0],len(y["trace"])
                v,bill=measured[k]
                obj.add(v)
                events.append(dict(kind="answer",fact=asdict(v),bill=bill,
                                   after=asdict(obj.read(q.view("feedback"),b))))
                del remaining[m][q.root]
        old,info,readers=freeze(models,book,c)
        events.append(dict(kind="freeze",old=asdict(old),info=info,
                           records={m:len(z.rows) for m,z in readers.items()}))
        candidates={m:installed.add(Layer(Choice(WAIT),old,readers[m])) for m in MODES}
        waves={m:[] for m in MODES}
        for r in practice:
            a=execute(arena,events,r,ps,installed,proposals,"ordinary")
            n=execute(arena,events,r,ps,early,proposals,"entry_first")
            first=tested(a,n,depth)
            for m,g in candidates.items():
                f=execute(arena,events,r,ps,g,proposals,"entry_"+m)
                if first:
                    p,b=first
                    o=marks18(n,depth)[0]
                    assert p.slot==0 and b==p.frame[10] and marks18(f,depth)[0]==(*o[:4],WAIT,None)
                    waves[m].append(fit_entry(p,f))
                else:
                    assert f["trace"]==a["trace"] and f["result"]==a["result"]
        plans={"current":installed}
        for m in MODES:
            start,_=fit(waves[m],"state",c)
            plans[m]=installed.add(Layer(start,old,readers[m]))
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",plans={m:x.spec() for m,x in plans.items()},tokens=names))
        goals,payment=batch(arena,events,ps,plans,proposals,panel,"panel_")
        decision=select(goals,payment,(*MODES,"current"))
        m=decision["role"]
        if m!="current":
            book={}
            models={m:ScopeReader(()) for m in ARMS}
        installed,token=plans[m],names[m]
        events.append(dict(kind="adopt",decision=decision,chosen=token))
        batch(arena,events,ps,dict(anchor=anchor,base=plans["current"],installed=installed,
                    **{m:plans[m] for m in MODES}),proposals,held,"held_")
    n=Counter()
    for x in events:
        if x["kind"]=="run":
            n.update({x["role"]:1,"episodes":1,"steps":len(x["trace"])})
    return dict(events=events,worlds=arena.archive(),counts=n,initial=initial,final=token)


def jobs():
    return [(i,C["seed_start"]+i,*args) for i,_,*args in old_jobs()]


def life(job):
    i,s,*args=job
    ps,base,tag,proposals,book,support,parent=recover(i,*args)
    row=study(ChangingArena(s),ps,base,tag,proposals,book,support,C,s)
    row.update(index=i,seed=s,source_seed=parent)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(row,f,separators=(",",":"),allow_nan=False)
    return row["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    totals=Counter()
    pins={}
    code=1
    try:
        assert H==14
        for q in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V318/q).read_bytes())["code"]==0
        m=json.loads((V318/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(m["seeds"])
        pins={k:digest(REPO/k) for k in m["inputs"]}
        assert pins==m["inputs"]
        paths=[*(V318/q for q in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V318/"run1/data"/f"{C318['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/q for q in ("run_319.py","test_319.py","MODEL.md","contract.json")),
               REPO/"src/rfl_disagreement_scope_v319/__init__.py"]
        pins.update((str(k.relative_to(REPO)),digest(k)) for k in paths)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],inputs=pins,contract=C))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                totals.update(n)
                print(j[1],n["episodes"],n["steps"],flush=True)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,pins=len(pins),
                                   elapsed=time.perf_counter()-t,parameter_updates=0))


if __name__=="__main__":
    main()
