"""Spend probes on real intended choices before the answer is known, then practise the whole revision."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V322=HERE.parent/"post_feedback_pairs_v322"
sys.path.insert(0,str(V322))
from run_322 import (C as C322,Drive as Earlier,Layer as EarlierLayer,ARMS as OLD_ARMS,
                     Session,Identity,ChangingArena,rr,read,recover as r321,jobs as old_jobs,
                     sites as old_sites,from_tape,busy321,batch,select,digest,normalize,write,roots,shared_prefix)
from rfl_live_probe_v320 import response
from rfl_post_feedback_pairs_v322 import Memory
from rfl_prospective_unknown_v323 import ACTIONS,MODES,Site,Visit,Fact,Want,Model,allocate

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
ARMS=("targeted","coverage")


def site(d):
    return Site(d["root"],d["tick"],tuple(d["past"]),tuple(d["current"]),d["action"])


def answer(d):
    return Fact(site(d["site"]),d["trial"],d["base"],d["result"],tuple(d["bill"]))


def recover(i,*args):
    ps,older,token,proposed,old,facts,parent=r321(i,*args)
    raw=read(V322/"run1/data"/f"{C322['seed_start']+i}.json.gz")
    assert (raw["initial"],raw["source_seed"])==(token,parent)
    mem={a:Memory(old,facts) for a in OLD_ARMS}
    inherited=Model(old,facts) if token==raw["final"] else Model()
    for e in raw["events"]:
        what,role=e["kind"],e.get("role")
        if what=="cycle":
            assert e["token"]==token
            keep=token==raw["final"]
            depth=len(older.layers)
        elif role in ("ordinary","diagnose_current","practice_current"):
            for p in old_sites(e,depth):
                v=Visit(p,e["result"])
                for m in mem.values():
                    m.learn(v)
                if keep:
                    inherited.learn((v,))
        elif what=="receipt":
            x=answer(e["fact"])
            for a in (OLD_ARMS if e["arm"]=="shared" else (e["arm"],)):
                mem[a].hear(x)
            if keep:
                inherited.hear(x)
        elif what=="drafts":
            drafts=e["plans"]
            assert drafts["current"]==older.spec()
        elif what=="adopt":
            choice=e["decision"]["role"]
            if choice!="current":
                older=older.add(EarlierLayer(choice,mem["coverage" if choice=="coverage" else "active"].view))
                assert older.spec()==drafts[choice]
                mem={a:Memory() for a in OLD_ARMS}
            token=e["chosen"]
    assert token==raw["final"]
    e=next(v for v in reversed(raw["events"]) if v.get("role")=="held_installed")
    d=Earlier(e["case"],ps,older,proposed)
    seen=rr(e).trace
    assert all(o.at.action==d.act(j,o.at.x,o.at.base,seen[:j]) for j,o in enumerate(seen))
    assert normalize(d.route)==e["route"]
    return ps,Plan(older),token,proposed,tuple(inherited.visits.values()),tuple(inherited.facts.values()),raw["seed"]


@dataclass(frozen=True)
class Layer:
    mode:str
    reader:object=None
    tick:int=-1
    action:int=-1

    def spec(self):
        return dict(mode=self.mode,tick=self.tick,action=self.action,
                    nominal=len(self.reader.visits) if self.reader is not None else 0,
                    pairs=len(self.reader.facts) if self.reader is not None else 0)


@dataclass(frozen=True)
class Plan:
    prior:object
    layers:tuple=()

    def add(self,head):
        return Plan(self.prior,(*self.layers,head))

    def spec(self):
        return dict(prior=self.prior.spec(),layers=[a.spec() for a in self.layers])


def busy(row):
    return busy321(row["prior"]) or any(a!=b for _,a,b in row["visits"])


class Drive:
    def __init__(self,root,ps,plan,proposed):
        self.root=root
        self.old=Earlier(root,ps,plan.prior,proposed)
        self.layers=plan.layers
        self.done=[False]*len(self.layers)
        self.nominated=[False]*len(self.layers)
        self.route=[]

    def act(self,t,x,base,trace):
        a=self.old.act(t,x,base,trace)
        h=self.old.route[-1]
        seen,pitched=[],[]
        if t and x[-1] and not busy(h):
            prev=trace[-1]
            for i,L in enumerate(self.layers):
                if self.done[i]:
                    continue
                s=Site(self.root,t,(*prev.at.x,prev.at.action,*response(prev)),tuple(x),a)
                b=a
                if L.mode=="force" and L.tick==t:
                    b=L.action
                elif L.mode in ("scout","witness") and not self.nominated[i]:
                    if (q:=L.reader.want(s)) is not None:
                        pitched.append((i,asdict(q)))
                        self.nominated[i]=True
                        if L.mode=="witness":
                            b=q.trial
                elif L.mode in MODES:
                    b,_=L.reader.choose(s,L.mode=="diagonal")
                seen.append((i,a,b))
                if b!=a:
                    self.done[i]=True
                    a=b
                    break
        self.route.append(dict(prior=h,visits=seen,nominations=pitched))
        return a


class Episode(Session):
    def __init__(self,world,r,ps,plan,p):
        super().__init__(world,Identity(),None)
        self.drive=Drive(r,ps,plan,p)

    def inspect(self):
        z=super().inspect()
        if z is not None:
            v,j=z
            return replace(v,action=self.drive.act(v.t,v.x,v.base,self.trace)),j
        return None


def execute(arena,e,r,ps,plan,p,role):
    k=Episode(arena.specs[r],r,ps,plan,p)
    y=asdict(k.finish())
    row=dict(kind="run",role=role,case=r,route=k.drive.route,
             fork=k.drive.old.old.old.old.base.base.base.core.fork,**y)
    e.append(row)
    return row


def visits(row,d):
    return tuple(Visit(from_tape(row["case"],t,a,row["trace"]),row["result"])
                 for t,r in enumerate(row["route"]) for i,a,_ in r["visits"] if i==d)


def move(row,d):
    return next(((t,a,b) for t,r in enumerate(row["route"]) for i,a,b in r["visits"] if i==d and a!=b),None)


def nomination(row,d):
    v=next((o for r in row["route"] for i,o in r["nominations"] if i==d),None)
    if v is not None:
        return Want(site(v["site"]),v["trial"],v["reason"])
    return None


def matched(a,y,q,d):
    s,b=q.site,q.trial
    assert move(y,d)==(s.tick,s.action,b)
    shared_prefix(a,y,s.tick)
    assert a["trace"][s.tick]["at"]["action"]==s.action
    assert y["trace"][s.tick]["at"]["action"]==b
    assert not (a["result"]|y["result"]) & ~s.current[-1]
    return Fact(s,b,a["result"],y["result"],(len(a["trace"]),len(y["trace"])))


def banks(arena,w,c):
    return tuple(roots(arena,o+1000*w,c["zones"],c[k]) for o,k in (
        (7320000,"ordinary_each"),(7420000,"diagnostic_each"),(7520000,"scout_each"),
        (7620000,"panel_each"),(7720000,"held_each")))


def study(arena,ps,anchor,initial,p,inherited_v,inherited_f,c,seed,run=execute):
    mem=Model(inherited_v,inherited_f)
    token,installed=initial,anchor
    e=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        normal,diagnostic,scouts,panel,held=banks(arena,w,c)
        d=len(installed.layers)
        observer=installed.add(Layer("observe"))
        e.append(dict(kind="cycle",wave=w,world=world,token=token,normal=normal,diagnostic=diagnostic,
                      scouts=scouts,panel=panel,held=held,ordinary=len(mem.visits),pairs=len(mem.facts)))
        fail=[]
        def fork(a,q,role):
            f=installed.add(Layer("force",tick=q.site.tick,action=q.trial))
            return matched(a,run(arena,e,a["case"],ps,f,p,role),q,d)

        for roots_,role in ((normal,"ordinary"),(diagnostic,"diagnose_current")):
            for r in roots_:
                a=run(arena,e,r,ps,observer,p,role)
                s=visits(a,d)
                mem.learn(s)
                if role=="diagnose_current" and a["result"]!=3 and s:
                    fail.append((a,tuple(k.site for k in s)))
        order=Random(seed+100*w)
        order.shuffle(fail)
        for a,s in fail[:c["failure_buy"]]:
            question=mem.view.at_failure(s,order.sample(ACTIONS,len(ACTIONS)))
            e.append(dict(kind="failure_question",question=asdict(question)))
            result=fork(a,question.want,"failure_trial")
            mem.hear(result)
            e.append(dict(kind="failure_answer",fact=asdict(result)))

        # The chooser consumes only the nominations made at actually reached live states.
        # Ordinary results are put in the learners only after both paid lists have been fixed.
        frozen=mem.view
        offer=installed.add(Layer("scout",frozen))
        witness=installed.add(Layer("witness",frozen))
        originals={}
        asks=[]
        for r in scouts:
            a=run(arena,e,r,ps,offer,p,"scout")
            originals[r]=a
            if (s:=nomination(a,d)) is not None:
                asks.append(s)
        picks=allocate(frozen,tuple(asks),c["prospective_buy"])
        e.append(dict(kind="committed",offered=[asdict(s) for s in asks],
                      lists={a:[asdict(q) for q in qs] for a,qs in picks.items()}))
        for a in originals.values():
            # Only visits of the frozen scout were needed to build the bank; result is now ordinary fact.
            mem.learn(visits(a,d))
        by_arm={a:Model(mem.visits.values(),mem.facts.values()) for a in ARMS}
        measured={}
        for arm,qs in picks.items():
            for q in qs:
                s=q.want.site
                R=by_arm[arm].view
                b0,_=R.choose(s)
                fresh=s.root not in measured
                if fresh:
                    measured[s.root]=fork(originals[s.root],q.want,"prospective_"+arm)
                f=measured[s.root]
                assert f.site==s and f.trial==q.want.trial
                by_arm[arm].hear(f)
                b1,_=by_arm[arm].view.choose(s)
                e.append(dict(kind="answer",arm=arm,fact=asdict(f),physical=fresh,before=b0,after=b1,
                              paid=f.bill[1]))
        a,b,f=by_arm["targeted"].view,by_arm["coverage"].view,mem.view
        plans={"current":installed,"coverage":installed.add(Layer("coverage",b)),
               "diagonal":installed.add(Layer("diagonal",a)),"no_answer":installed.add(Layer("no_answer",f)),
               "targeted":installed.add(Layer("targeted",a))}
        tokens={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        e.append(dict(kind="drafts",plans={m:v.spec() for m,v in plans.items()},tokens=tokens))
        values,paid=batch(run,arena,e,ps,plans,p,panel,"panel_")
        decision=select(values,paid,("coverage","diagonal","no_answer","targeted","current"))
        role=decision["role"]
        token,installed=tokens[role],plans[role]
        mem=Model(a.visits,a.facts) if role=="current" else Model()
        e.append(dict(kind="adopt",decision=decision,chosen=token))
        batch(run,arena,e,ps,dict(plans,installed=installed,witness=witness),p,held,"held_")
    out=Counter()
    for r in e:
        if r["kind"]=="run":
            out.update({r["role"]:1,"episodes":1,"steps":len(r["trace"])})
    return dict(initial=initial,final=token,events=e,worlds=arena.archive(),counts=out)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in old_jobs()]


def life(j):
    i,s,*args=j
    ps,base,tag,p,v,f,parent=recover(i,*args)
    z=study(ChangingArena(s),ps,base,tag,p,v,f,C,s)
    z.update(index=i,seed=s,source_seed=parent)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as stream:
            json.dump(z,stream,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    totals,pins,code=Counter(),{},1
    try:
        for k in ("run1/exit.json","review1/exit.json","recount2/exit.json","diagnose1/exit.json"):
            assert json.loads((V322/k).read_bytes())["code"]==0
        previous=json.loads((V322/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(previous["seeds"])
        pins={k:digest(REPO/k) for k in previous["inputs"]}
        assert pins==previous["inputs"]
        paths=[*(V322/k for k in ("run1/start.json","run1/exit.json","review1/exit.json","recount2/exit.json")),
               *(V322/"run1/data"/f"{C322['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/k for k in ("contract.json","MODEL.md","run_323.py","test_323.py")),
               REPO/"src/rfl_prospective_unknown_v323/__init__.py"]
        pins.update((str(k.relative_to(REPO)),digest(k)) for k in paths)
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(j[:2]) for j in work]))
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
        write(OUT/"exit.json",dict(code=code,totals=totals,pins=len(pins),parameter_updates=0,
                                   elapsed=time.perf_counter()-t))


if __name__=="__main__":
    main()

