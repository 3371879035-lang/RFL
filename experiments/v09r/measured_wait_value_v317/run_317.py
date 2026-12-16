"""Teach the entry selector with physical outcomes of its exact learned continuation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass,replace
from pathlib import Path
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V316=HERE.parent/"feedback_reconsideration_v316"
sys.path.insert(0,str(V316))
from run_316 import (C as C316,Drive,Layer,Choice,Runtime,ChangingArena,H,ACT,WAIT,
                     ask,batch,digest,execute,extract,fit,jobs as jobs_316,marks,normalize,
                     read,recover as old_recover,roots,rr,select,write)


C=json.loads((HERE/"contract.json").read_bytes())
METHODS=("force","proxy","direct")
OUT=HERE/"run1"


@dataclass(frozen=True)
class Evidence:
    first: object
    forced: int
    own: int

    def project(self,direct):
        v=self.own if direct else self.forced
        return replace(self.first,results=(*self.first.results[:2],v))


def recover(i,*args):
    ps,base,tag,proposals,_,warm,parent=old_recover(i,*args)
    z=read(V316/"run1/data"/f"{C316['seed_start']+i}.json.gz")
    assert z["initial"]==tag and z["source_seed"]==parent
    scope=dict(warm) if tag==z["final"] else {}
    for e in z["events"]:
        k=e["kind"]
        role=e.get("role")
        if k=="cycle":
            assert e["current"]==tag
            depth=len(base.layers)
            same=tag==z["final"]
            actual={}
        elif role=="ordinary" and same:
            actual[e["case"]]=e
        elif role=="scheduled_next" and same:
            p=extract(actual[e["case"]],e,depth,1)
            if p:
                scope[p.key]=p
        elif k=="question" and same:
            v=e["case"]
            q=scope[v["root"],v["slot"]]
            assert normalize(asdict(q))==v
        elif role=="extra_wait" and same:
            scope[q.key]=replace(q,results=(*q.results[:2],e["result"]))
            p=extract(actual[q.root],e,depth,q.slot+1)
            if p:
                assert p.key not in scope
                scope[p.key]=p
        elif k=="drafts":
            models=e["plans"]
            assert models["current"]==base.spec()
        elif k=="adopt":
            m=e["decision"]["role"]
            if m!="current":
                a=models[m]["layers"][-1]
                base=base.add(Layer(a["method"],Choice(**a["entry"]),Choice(**a["late"]),a["slot"]))
                assert base.spec()==models[m]
            tag=e["chosen"]
    assert tag==z["final"]
    e=next(o for o in reversed(z["events"]) if o.get("role")=="held_installed")
    d=Drive((Runtime(p) for p in ps),base,proposals)
    tape=rr(e).trace
    assert all(d.act(t,v.at.x,v.at.base,tape[:t])==v.at.action for t,v in enumerate(tape))
    assert normalize(d.log)==e["route"]
    return ps,base,tag,proposals,scope,z["seed"]


def banks(arena,w,c):
    return tuple(roots(arena,i+1000*w,c["zones"],c[k]) for i,k in
                 ((4720000,"development_each"),(4820000,"practice_each"),
                  (4920000,"panel_each"),(5020000,"held_each")))


def add(book,p):
    if p.key in book:
        a=book[p.key]
        assert a.frame==p.frame and a.process==p.process and a.results[:2]==p.results[:2]
    else:
        book[p.key]=p


def observed_entry(a,n,f,d,depth):
    q=extract(a,n,depth,0)
    dirs=marks(d,depth)
    p=extract(a,f,depth,1)
    if q is None:
        assert not dirs and not p and d["trace"]==a["trace"] and d["result"]==a["result"]
        return None,()
    first=marks(n,depth)[0]
    assert marks(f,depth)[0]==(*first[:-1],WAIT)
    assert dirs[0]==(*first[:-1],WAIT)
    m=marks(d,depth,"edits")
    if m:
        r=extract(a,d,depth,m[0][1])
    else:
        assert d["trace"]==a["trace"] and d["result"]==a["result"]
        r=None
    return Evidence(q,f["result"],d["result"]),tuple(x for x in (p,r) if x is not None)


def candidates(base,records,late,c):
    proxy,a=fit([r.project(False) for r in records],"state",c)
    direct,b=fit([r.project(True) for r in records],"state",c)
    return dict(force=base.add(Layer("forced",proxy,Choice(ACT))),
                proxy=base.add(Layer("feedback",proxy,late)),
                direct=base.add(Layer("feedback",direct,late))),dict(proxy=a,direct=b)


def study(arena,ps,anchor,initial,proposals,book,c,seed):
    installed,token=anchor,initial
    e=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        dev,practice,panel,held=banks(arena,w,c)
        e.append(dict(kind="cycle",wave=w,world=world,current=token,prior=len(book),
                      dev=dev,practice=practice,panel=panel,held=held))
        depth=len(installed.layers)
        first,next=installed.script(0),installed.script(1)
        actual,pool={},{}
        for r in dev:
            a=actual[r]=execute(arena,e,r,ps,installed,proposals,"dev_base")
            b=execute(arena,e,r,ps,next,proposals,"dev_force")
            if (q:=extract(a,b,depth,1)) is not None:
                book[q.key]=q
                if q.possible():
                    pool[q.key]=q
        for k in range(c["deep_questions"]):
            q=ask(book.values(),pool.values(),c,seed+100*w+k)
            if q is None:
                break
            p,v=q
            e.append(dict(kind="question",case=asdict(p),choices=v))
            b=execute(arena,e,p.root,ps,installed.script(p.slot+1),proposals,"dev_delay")
            book[p.key]=replace(p,results=(*p.results[:2],b["result"]))
            v=extract(actual[p.root],b,depth,p.slot+1)
            if v:
                assert v.key not in book and v.frame[0]>p.frame[0]
                book[v.key]=v
                if v.possible():
                    pool[v.key]=v
            del pool[p.key]
            e.append(dict(kind="answer",case=asdict(book[p.key]),reached=asdict(v) if v else None))
        late,info=fit(book.values(),"feedback",c)
        e.append(dict(kind="freeze",late=asdict(late),info=info))
        learned=installed.add(Layer("feedback",Choice(WAIT),late))
        records=[]
        for r in practice:
            a=execute(arena,e,r,ps,installed,proposals,"ordinary")
            b=execute(arena,e,r,ps,first,proposals,"entry_act")
            f=execute(arena,e,r,ps,next,proposals,"entry_force")
            d=execute(arena,e,r,ps,learned,proposals,"entry_own")
            q,more=observed_entry(a,b,f,d,depth)
            if q:
                records.append(q)
                for v in more:
                    add(book,v)
        drafts,info=candidates(installed,records,late,c)
        plans={"current":installed,**drafts}
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in METHODS}}
        e.append(dict(kind="drafts",plans={m:x.spec() for m,x in plans.items()},info=info,tokens=names))
        scores,paid=batch(arena,e,ps,plans,proposals,panel,"panel_")
        answer=select(scores,paid,(*METHODS,"current"))
        name=answer["role"]
        installed,token=plans[name],names[name]
        if name!="current":
            book={}
        e.append(dict(kind="adopt",chosen=token,decision=answer))
        batch(arena,e,ps,dict(anchor=anchor,base=plans["current"],installed=installed,**drafts),
              proposals,held,"held_")
    n=Counter()
    for x in e:
        if x["kind"]=="run":
            n.update({x["role"]:1,"episodes":1,"steps":len(x["trace"])})
    return dict(events=e,worlds=arena.archive(),counts=n,initial=initial,final=token)


def jobs():
    return [(i,C["seed_start"]+i,*q) for i,_,*q in jobs_316()]


def life(job):
    i,s,*args=job
    ps,base,token,proposals,book,parent=recover(i,*args)
    z=study(ChangingArena(s),ps,base,token,proposals,book,C,s)
    z.update(index=i,seed=s,source_seed=parent)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    counts=Counter()
    pins={}
    code=1
    try:
        assert H==14
        for q in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V316/q).read_bytes())["code"]==0
        m=json.loads((V316/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(m["seeds"])
        pins={k:digest(REPO/k) for k in m["inputs"]}
        assert pins==m["inputs"]
        cells=[*(V316/q for q in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V316/"run1/data"/f"{C316['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/q for q in ("run_317.py","test_317.py","MODEL.md","contract.json"))]
        pins.update((str(x.relative_to(REPO)),digest(x)) for x in cells)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],inputs=pins,contract=C))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                counts.update(n)
                print(j[1],n["episodes"],n["steps"],flush=True)
        assert counts["episodes"]<=C["max_episodes"] and counts["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=counts,pins=len(pins),elapsed=time.perf_counter()-t,
                                   parameter_updates=0))


if __name__=="__main__":
    main()
