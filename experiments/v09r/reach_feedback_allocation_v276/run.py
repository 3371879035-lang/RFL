"""Real receipt-driven front allocation, followed by independent whole confirmation."""
import os
for n in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[n]="1"
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import gzip,json,time

from route_feedback import V275,ArrivalMemory,Context,conduct
from reach import Target,explore,V274,LocalLearner,origins,receive,plan,nested
from boundary import Policy,dlt

spec=spec_from_file_location("v275_physical_kernel",V275/"run.py")
V=module_from_spec(spec);spec.loader.exec_module(V)
G,E,F,L,W=V.G,V.E,V.F,V.L,V.W
window,play,sha,put=V.window,V.play,V.sha,V.put
HERE=Path(__file__).resolve().parent;OUT=HERE/"run1"
C=json.loads((HERE/"contract.json").read_bytes());A=C["arms"];T=A[1];M="local_revision"


def read(p):
    with gzip.open(p,"rt",encoding="utf8") as f:return json.load(f)


def cases():
    for p in sorted((V274/"run1/data").glob("*.gz")):
        j=read(p)
        for c in j["life"]:
            if c["draft"][M]["kind"]=="local evidence":
                yield p,j,c["cycle"]


def canon(x):return json.loads(json.dumps(x))


def restore(src,end,raw):
    """Reproduce the real learner through the selected proposal, not its historical assessment."""
    a=LocalLearner(src)
    for c in raw["life"][:end+1]:
        t=c["cycle"]
        for q in c["practice"]["played"][M]:
            r=q["fact"]
            fact,event=receive(a,r["id"],t,dict(point=dict(atoms=r["atoms"])),[v["req"] for v in q["played"]])
            assert canon(fact)==r and canon(event)==q["new_hypotheses"]
        h,kind=a.draft(t)
        assert dict(cut=canon(h),kind=kind,policy=canon(a.policy(h).state()))==c["draft"][M]
        if t==end:break
        played={r["task"]:r["results"] for r in c["validation"]["played"]}
        for q in c["validation"]["feedback"][M]:
            r=q["fact"];k=r["id"].split("/")[-1];z=played[k]
            x,y=z[M+"/current"],z[M+"/nomination"];p=plan(x["chosen"]),plan(y["chosen"])
            assert p in (a.pair,a.pair[::-1])
            before,after=(x,y) if p==a.pair else (y,x)
            fact,event=receive(a,r["id"],t,dict(point=dict(atoms=r["atoms"])),[before["req"],after["req"]])
            assert canon(fact)==r and canon(event)==q["new_hypotheses"]
    assert kind=="local evidence" and nested(h)
    state=raw["life"][end]["before"][M]
    active=Policy(state["root"],state["origin"][0],state["rules"])
    assert canon(active.state())==state
    return a,h,active


def operations(initial):
    def observed(r):
        f=r.frame() if r.active() else None
        return E.public_values(r.o,f,r.recent,r.last)[0] if f is not None else None
    def legal(r):
        return [int(j) for j,s in enumerate(r.o.legal[:8]) if s] if r.active() else []
    def step(raw,r,a,i):
        q=r.fork()
        q.o,event=W.P.actual_step(q.w,a)
        q.trace.append(event);q.recent.append(q.o.hero);q.last=a;q.step+=1
        p=G.activate(q,initial,q.frame()) if q.active() else None
        return (dict(id="edge/"+str(i),phase=raw["phase"],map=raw["map"],prefix=q.trace,
                     at=q.w.t,point=p,complete=not q.active()),q)
    return observed,legal,step


def physical(roots,initial,target,score):
    return explore(roots,*operations(initial),target,score,C["edge_budget"],C["depth"])


def interleave(starts,a,t,initial,aim,book,use_feedback):
    def ask(block,pool,steps):
        viable=[(j,p) for j,p in pool if a.relevant(p[0])]
        menu=[(j,p) for j,p in viable if aim(p[0])] or viable
        if not menu:
            return None
        ready=[p[0] for j,p in menu]
        k,info=a.ask(ready,True);j,pair=menu[k];raw=pair[0]
        runs=[G.play(pair,initial,p) for p in (a.D,a.O)]
        fact,opened=receive(a,f'practice/{t}/{raw["id"]}',t,raw,[e["req"] for e in runs])
        return j,dict(id=raw["id"],ready=[q["id"] for q in ready],information=info,played=runs,
                      target=aim(raw),fact=fact,opened=opened)
    return conduct(starts,*operations(initial),aim,aim.dist,Context(aim),t,book,use_feedback,
                   C["edge_budget"],C["max_pairs"],C["depth"],ask)


def run_case(i,path,source_round,rep):
    ar=read(path)
    source=next(r for r in origins() if r["seed"]==ar["origin"]["seed"] and r["cycle"]==ar["origin"]["cycle"])
    seed=C["seed_start"]+10*i+rep
    if F.BANK is None:
        F.BANK=W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    common,_=L.load_parent(source["source"]-26561800)
    initial=E.Actor(common,tuple(source["scope"]),tuple(source["macro"]),source["original_rule"])
    assert initial.identity==source["before"]["root"]
    model={};live={}
    for m in A:
        model[m],h,live[m]=restore(source,source_round,ar)
    parent,change=model[T].policy(h[1]),model[T].policy(h)
    actual_rows=model[T].rows[:]
    t0=Target(model[T],parent,change,actual_rows);assert t0.refs
    where=ar["life"][source_round]["layout"]
    first="shift" if where=="shift" else "old";other="old" if first=="shift" else "shift"
    film=[];route={m:ArrivalMemory() for m in A}
    for r,ph in enumerate((first,other,other,first)):
        t=source_round+1+r;off=220000+3000*r
        before={m:p.state() for m,p in live.items()}
        cap,_,starts=window(seed,ph,off,C["departure"],initial)
        reports={};draft={}
        for m in A:
            a=model[m];task=Target(a,parent,change,a.rows)
            log,feedback=interleave(starts,a,t,initial,task,route[m],m==T)
            p,kind=a.draft(t)
            reports[m]=dict(search=log,feedback=feedback)
            draft[m]=dict(rule=p,kind=kind)
        new={m:model[m].policy(draft[m]["rule"]) for m in A}
        alternatives={m:model[m].policy(draft[m]["rule"][1]) if draft[m]["rule"] and nested(draft[m]["rule"]) else live[m]
                      for m in A}
        scopes={m:Target(model[m],alternatives[m],new[m],model[m].rows) for m in A}
        modified=[m for m in A if new[m].id!=live[m].id]
        vc,normal,fo=window(seed,ph,off+1000,C["validation"],initial)
        if modified:
            q,got,pool=physical(fo,initial,lambda x:any(scopes[m](x) for m in modified),
                                lambda a:min(scopes[m].dist(a) for m in modified))
        else:
            q=None;got=[];pool=fo
        focal={}
        for m in modified:
            for x in [p for p in got if scopes[m](p[0])][:2]:focal[x[0]["id"]]=x
        for x in pool:
            if len(focal)>=C["max_focus"]:break
            if model[T].relevant(x[0]):focal.setdefault(x[0]["id"],x)
        selected=normal+list(focal.values())
        cs={a["id"]:a for a,_ in selected}
        ps={m+"/current":p for m,p in live.items()}
        ps["original_hypothesis"]=change;ps["original_parent"]=parent
        for m in modified:
            ps[m+"/candidate"]=new[m]
            if alternatives[m].id!=live[m].id:ps[m+"/parent"]=alternatives[m]
        actual=play(selected,initial,ps)
        after={m:[] for m in A};keep={m:False for m in A}
        for m in modified:
            a=model[m];effect=[]
            for row in actual:
                u,v=(row["results"][m+k] for k in ("/current","/candidate"))
                effect+=dlt(u["req"],v["req"])
                x=cs[row["task"]]
                if a.relevant(x):
                    p=plan(u["chosen"]),plan(v["chosen"])
                    if p in (a.pair,a.pair[::-1]):
                        seen=[u["req"],v["req"]] if p==a.pair else [v["req"],u["req"]]
                        z,b=receive(a,f'validation/{t}/{x["id"]}',t,x,seen)
                        after[m].append(dict(fact=z,opened=b))
            keep[m]=1 in effect and -1 not in effect
            if keep[m]:live[m]=new[m]
        film.append(dict(cycle=r,epoch=t,layout=ph,before=before,capture=cap,practice=reports,
                         draft={m:dict(**draft[m],policy=p.state()) for m,p in new.items()},
                         validation=dict(capture=vc,search=q,actual=actual,feedback=after),
                         kept=keep,after={m:p.state() for m,p in live.items()}))
    held={}
    for w,off in (("old",233000),("shift",234000)):
        c,n,f=window(seed,w,off,C["held"],initial,True)
        selected=n+f
        held[w]=dict(capture=c,played=play(selected,initial,{**live,"original_hypothesis":change,"original_parent":parent}))
    return dict(seed=seed,case_index=i,source_v274=ar["seed"],source_round=source_round,rep=rep,
                original_rule=source["original_rule"],fixed_pair=list(model[T].pair),initial_h=h,
                life=film,held=held,final={m:p.state() for m,p in live.items()})


def tally(z):
    n=Counter(lives=1)
    def pre(k,c):
        n[k+"_prefix_steps"]+=sum(r["steps"] for m in ("ordinary","searches") for r in c[m])
    def panel(k,c,rows):
        pre(k,c)
        p=[r for x in rows for r in x["results"].values()]
        n.update({k+"_tasks":len(rows),k+"_suffix_steps":sum(r["steps"] for r in p),k+"_runs":len(p)})
    for c in z["life"]:
        n["cycles"]+=1;pre("practice",c["capture"])
        for m,a in c["practice"].items():
            n.update({m+"_reach_steps":a["search"]["steps"],m+"_practice_pairs":len(a["feedback"]),
                      m+"_practice_steps":sum(r["steps"] for f in a["feedback"] for r in f["played"])})
        v=c["validation"];panel("confirmation",v["capture"],v["actual"])
        n["confirmation_explore_steps"]+=v["search"]["steps"] if v["search"] else 0
    for v in z["held"].values():panel("held",v["capture"],v["played"])
    return n


def execute(args):
    z=run_case(*args)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return tally(z)


def main():
    OUT.mkdir();(OUT/"data").mkdir()
    pins=json.loads((V275/"run1/start.json").read_bytes())["pins"]
    assert all(sha(p)==v for p,v in pins.items())
    pins.update({str(HERE/p):sha(HERE/p) for p in ("MODEL.md","contract.json","route_feedback.py","run.py","test_route_feedback.py")})
    cohort=[(p,i,j) for p,j,i in cases()]
    assert len(cohort)==4
    tasks=[(i,p,t,r) for i,(p,t,_) in enumerate(cohort) for r in range(C["replicates"])]
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,
        cohort=[(str(p),t,z["seed"]) for p,t,z in cohort],queue=[(i,t,r) for i,p,t,r in tasks]))
    n=Counter();st=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for i,q in enumerate(pool.map(execute,tasks,chunksize=1),1):
                n.update(q)
                if i%4==0:print(i,"new receipt-allocation lives complete",round(time.perf_counter()-st,3),flush=True)
        steps=sum(v for k,v in n.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==v for p,v in pins.items())
        result=dict(exit=0,counts=n,steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-st)
        put(OUT/"native.json",result);print(json.dumps(result),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),completed_ordered=n));raise


if __name__=="__main__":main()
