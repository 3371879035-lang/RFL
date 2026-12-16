
"""Measure and learn an untried action-at-time composition from real failed replies."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from types import SimpleNamespace
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V328=HERE.parent/"own_choice_counterevidence_v328"
sys.path.insert(0,str(V328))
import run_328 as old
from run_328 import (ACTIONS, Fact, Frame, Own, Question, actual, batch, digest, learn_natural,
                     normalize, observed, question, read, roots, rr, select, site, write)
from run_327 import ChangingArena, Identity, Session, frames
from dispatch import Plant
from rfl_compound_feedback_v329 import Book, CommonBook, Family, alternatives, propose, repairs

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
MODES=("base","single","flat","linked")
PRIORITY=("base","single","flat","linked","current")


def receipt(r):
    return Fact(question(r["q"]),r["native"],r["changed"],tuple(r["steps"]))


def restore(i,*args):
    ps,plan,tag,p,nom,tried,own,parent=old.recover(i,*args)
    raw=read(old.OUT/"data"/f"{old.C['seed_start']+i}.json.gz")
    assert (raw["initial"],raw["source_seed"])==(tag,parent)
    memory={a:list(tried) for a in old.ARMS}
    selected=list(own)
    phases=[]
    for n in raw["events"]:
        k,r=n["kind"],n.get("role")
        if k=="cycle":
            assert n["token"]==tag
            d=len(plan.layers)
            w=dict(plan=plan,token=tag,ref={},questions={},answers=defaultdict(dict))
            phases.append(w)
        elif r in ("ordinary","probe_base","self_base"):
            learn_natural(nom,n,frames(n,d))
            if r=="self_base":
                w["ref"][n["case"]]=n
        elif k=="probe_fact":
            f=receipt(n["record"])
            for arm in old.ARMS:
                memory[arm].append(f)
        elif k=="own_fact":
            x=n["record"]
            selected.append(Own(receipt(x["fact"]),x["raw"],x["performed"]))
        elif k=="question":
            w["questions"][n["root"]]=receipt(n["original"])
        elif k=="answer":
            f=receipt(n["record"])
            memory[n["arm"]].append(f)
            w["answers"][f.q.frame.now.root][n["arm"],n["axis"]]=f
        elif k=="drafts":
            specs=n["plans"]
            assert normalize(plan.spec())==specs["current"]
            w["m"]=CommonBook(nom,memory["active"],selected)
        elif k=="adopt":
            mode=n["decision"]["role"]
            if mode!="current":
                b=(CommonBook(nom,memory["coverage"],selected) if mode=="coverage" else w["m"])
                plan=plan.add(old.Layer(mode,b))
                assert normalize(plan.spec())==specs[mode]
                nom=defaultdict(lambda:[0,0,0,0])
                memory={a:[] for a in old.ARMS}
                selected=[]
            tag=n["chosen"]
    assert tag==raw["final"]
    terminal=next(n for n in reversed(raw["events"]) if n.get("role")=="held_installed")
    d=old.Drive(terminal["case"],ps,plan,p)
    trace=rr(terminal).trace
    assert all(d.act(t,s.at.x,s.at.base,trace[:t])==s.at.action for t,s in enumerate(trace))
    assert normalize(d.route)==terminal["route"] and d.fork==terminal["fork"]
    return ps,Plan(plan),tag,p,nom,tuple(memory["active"]),tuple(selected),raw,phases


@dataclass(frozen=True)
class Layer:
    mode: str
    book: Book | None=None
    at: int=-1
    action: int=-1

    def spec(self):
        if self.book is None:
            counts=None
        else:
            b=self.book
            counts=(len(b.common.tried),len(b.common.own),len(b.joined),len(b.single))
        return dict(mode=self.mode,at=self.at,action=self.action,counts=counts)


@dataclass(frozen=True)
class Plan:
    prior: object
    layers: tuple=()

    def add(self,x):
        return Plan(self.prior,(*self.layers,x))

    def spec(self):
        return dict(prior=self.prior.spec(),layers=[z.spec() for z in self.layers])


class Drive:
    def __init__(self,root,ps,plan,p):
        self.root=root
        self.old=old.Drive(root,ps,plan.prior,p)
        self.layers=plan.layers
        self.origins={}
        self.history=defaultdict(list)
        self.used=set()
        self.route=[]

    @property
    def fork(self):
        return self.old.fork

    def act(self,t,x,base,trace):
        a=self.old.act(t,x,base,trace)
        prev=self.old.route[-1]
        free=prev["free"] and not any(d["reserved"] for d in prev["talk"])
        occupied=not free
        seen,talk=[],[]
        for i,L in enumerate(self.layers):
            if occupied or i in self.used:
                continue
            seen.append((i,a))
            if L.mode=="scan" or (L.mode=="fixed" and L.at!=t):
                continue
            s=site(self.root,t,x,a,trace[-1])
            o=self.origins.setdefault(i,s)
            f=Frame(o,s)
            if L.mode=="fixed":
                b,belief=L.action,None
            else:
                b,belief=L.book.decide(f,self.history[i],L.mode)
            self.history[i].append(f)
            assert b!=a
            talk.append(dict(layer=i,at=t,origin=o.tick,before=a,action=a if b is None else b,
                             belief=belief,reserved=b is not None))
            if b is not None:
                self.used.add(i)
                a=b
                occupied=True
        self.route.append(dict(prior=prev,free=free,seen=seen,talk=talk))
        return a


class Episode(Session):
    def __init__(self,w,r,ps,plan,p):
        super().__init__(w,Identity(),None)
        self.drive=Drive(r,ps,plan,p)

    def inspect(self):
        z=super().inspect()
        if z is None:
            return None
        s,j=z
        return replace(s,action=self.drive.act(s.t,s.x,s.base,self.trace)),j


def execute(arena,e,r,ps,plan,p,role):
    ep=Episode(arena.specs[r],r,ps,plan,p)
    done=ep.finish()
    row=dict(kind="run",case=r,role=role,route=ep.drive.route,fork=ep.drive.fork,**asdict(done))
    e.append(row)
    return row


def one_path(run,arena,e,ps,plan,p,base,q,role):
    row=run(arena,e,base["case"],ps,plan.add(Layer("fixed",at=q.frame.now.tick,action=q.action)),p,role)
    return observed(q,base,row)


def extend(e,base,taken,action,time,points,done,common,order,run,source,token):
    if repairs(action,taken) or repairs(time,taken):
        return None
    both=propose(taken,action,time,points,done,common,order)
    e.append(dict(kind="composition",source=source,case=base["case"],token=token,
                  taken=asdict(taken),action=asdict(action),time=asdict(time),
                  prior_questions=[asdict(q) for q in done],
                  offered=[asdict(x) for x in both] if both else None))
    if both is None:
        return None
    j=run(both[0],f"{source}_join")
    s=run(both[1],f"{source}_single")
    family=Family(taken,action,time,j)
    e.append(dict(kind="composition_answer",source=source,case=base["case"],token=token,
                  family=asdict(family),single=asdict(s),interaction=family.interaction))
    return family,s


def historical(e,ps,p,tag,raw,phases,seed,run):
    rng=Random(seed+59)
    joined,single=[],[]
    worlds={}
    for w in phases:
        for r,taken in w["questions"].items():
            d=w["answers"][r]
            a,t=d.get(("active","action")),d.get(("active","time"))
            if a is None or t is None or repairs(a,taken) or repairs(t,taken):
                continue
            initial=w["ref"][r]
            points=frames(initial,len(w["plan"].layers))
            spec=raw["worlds"][str(r)]
            archived=SimpleNamespace(specs={r:Plant(**spec)})
            # This wrapper only owns the archived incumbent for this paid
            # branch; the two old one-axis answers are not run again.
            staged=Plan(w["plan"])
            def evaluate(q,role):
                worlds[str(r)]=spec
                return one_path(run,archived,e,ps,staged,p,initial,q,role)
            b=extend(e,initial,taken,a,t,points,tuple(f.q for f in d.values()),
                     w["m"],rng.sample(ACTIONS,len(ACTIONS)),evaluate,"archive",w["token"])
            if b is not None and w["token"]==tag:
                joined.append(b[0])
                single.append(b[1])
    return joined,single,worlds


def banks(arena,w,c):
    return tuple(roots(arena,b+1000*w,c["zones"],c[j]) for b,j in (
        (10320000,"ordinary_each"),(10420000,"probe_each"),(10520000,"self_each"),
        (10620000,"panel_each"),(10720000,"held_each")))


def study(arena,ps,anchor,tag,p,nominal,priors,own,raw,phases,c,seed,run=execute):
    e=[]
    installed,token=anchor,tag
    nom=defaultdict(lambda:[0,0,0,0],{k:list(v) for k,v in nominal.items()})
    ordinary,selected=list(priors),list(own)
    joined,single,old_worlds=historical(e,ps,p,tag,raw,phases,seed,run)
    e.append(dict(kind="inherit",token=tag,ordinary=len(ordinary),own=len(selected),families=len(joined)))
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        learning,probe,practice,panel,held=banks(arena,w,c)
        rng=Random(seed+100*w)
        depth=len(installed.layers)
        e.append(dict(kind="cycle",wave=w,world=world,token=token,
                      learning=learning,probe=probe,practice=practice,panel=panel,held=held))
        scan=installed.add(Layer("scan"))

        def reference(r,role):
            a=run(arena,e,r,ps,scan,p,role)
            return a,frames(a,depth)

        for r in learning:
            a,points=reference(r,"ordinary")
            learn_natural(nom,a,points)
        for r in probe:
            a,points=reference(r,"probe_base")
            if points:
                bank=CommonBook(nom,ordinary)
                order=rng.sample(ACTIONS,len(ACTIONS))
                q=max((Question(f,b) for b in order for f in points if b!=f.now.action),key=bank.coverage)
                f=one_path(run,arena,e,ps,installed,p,a,q,"probe_alt")
                ordinary.append(f)
                e.append(dict(kind="probe_fact",receipt=asdict(f)))
            learn_natural(nom,a,points)
        question_count=0
        for r in practice:
            a,points=reference(r,"self_base")
            b=run(arena,e,r,ps,installed.add(Layer("linked",Book(nom,ordinary,selected,joined,single))),p,"self_chosen")
            move=actual(b,depth)
            if move is None:
                assert a["trace"]==b["trace"] and a["result"]==b["result"]
            else:
                f=next(f for f in points if f.now.tick==move["at"])
                assert f.origin.tick==move["origin"]
                q=Question(f,move["action"])
                take=observed(q,a,b)
                m=move["belief"]
                own=Own(take,m["raw"],m["value"])
                selected.append(own)
                e.append(dict(kind="own_fact",receipt=asdict(own)))
                if take.changed!=3 and take.direction<=0 and question_count<c["questions_each_wave"]:
                    question_count+=1
                    order=rng.sample(ACTIONS,len(ACTIONS))
                    menu=alternatives(q,points,order)
                    bank=CommonBook(nom,ordinary,selected)
                    want={l:bank.ask(q,v,"active") for l,v in menu.items()}
                    e.append(dict(kind="axis_question",case=r,source=asdict(take),
                                  offers={k:asdict(z[0]) if z else None for k,z in want.items()}))
                    proved={}
                    def path(q,role):
                        return one_path(run,arena,e,ps,installed,p,a,q,role)
                    for key,request in want.items():
                        if request is not None:
                            tested=path(request[0],f"axis_{key}")
                            ordinary.append(tested)
                            proved[key]=tested
                            e.append(dict(kind="axis_answer",axis=key,receipt=asdict(tested)))
                    if "time" in proved:
                        able=extend(e,a,take,proved["action"],proved["time"],points,
                                    tuple(x.q for x in proved.values()),CommonBook(nom,ordinary,selected),
                                    order,path,"fresh",token)
                        if able is not None:
                            joined.append(able[0])
                            single.append(able[1])
            learn_natural(nom,a,points)
        b=Book(nom,ordinary,selected,joined,single)
        policies={"current":installed,**{m:installed.add(Layer(m,b)) for m in MODES}}
        tags={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        e.append(dict(kind="drafts",tokens=tags,plans={k:z.spec() for k,z in policies.items()}))
        profile,paid=batch(run,arena,e,ps,policies,p,panel,"panel_")
        chose=select(profile,paid,PRIORITY)
        mode=chose["role"]
        installed,token=policies[mode],tags[mode]
        if mode!="current":
            nom=defaultdict(lambda:[0,0,0,0])
            ordinary,selected,joined,single=[],[],[],[]
        e.append(dict(kind="adopt",decision=chose,chosen=token))
        batch(run,arena,e,ps,dict(policies,installed=installed),p,held,"held_")
    counts=Counter()
    for z in e:
        if z["kind"]=="run":
            counts.update({z["role"]:1,"episodes":1,"steps":len(z["trace"])})
    return dict(initial=tag,final=token,archived_worlds=old_worlds,worlds=arena.archive(),events=e,counts=counts)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in old.jobs()]


def life(job):
    i,n,*args=job
    ps,plan,tag,p,nom,known,own,raw,phases=restore(i,*args)
    row=study(ChangingArena(n),ps,plan,tag,p,nom,known,own,raw,phases,C,n)
    row.update(index=i,seed=n,source_seed=raw["seed"])
    with (OUT/"data"/f"{n}.json.gz").open("xb") as dest:
        with gzip.open(dest,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(row,f,separators=(",",":"),allow_nan=False)
    return row["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    counts,pins,code=Counter(),{},1
    try:
        for f in ("run1/exit.json","review1/exit.json","hypothesis1/exit.json"):
            assert json.loads((V328/f).read_bytes())["code"]==0
        last=json.loads((old.OUT/"start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(last["seeds"])
        pins={k:digest(REPO/k) for k in last["inputs"]}
        assert pins==last["inputs"]
        extra=[*(V328/f for f in ("run1/start.json","run1/exit.json","review1/exit.json","hypothesis_readout.json")),
               *(old.OUT/"data"/f"{old.C['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/f for f in ("run_329.py","test_329.py","MODEL.md","contract.json")),
               REPO/"src/rfl_compound_feedback_v329/__init__.py"]
        pins.update((str(q.relative_to(REPO)),digest(q)) for q in extra)
        write(OUT/"start.json",dict(contract=C,seeds=[list(j[:2]) for j in work],inputs=pins))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,n in zip(work,pool.map(life,work),strict=True):
                counts.update(n)
                print(j[1],n["episodes"],n["steps"],flush=True)
        assert counts["episodes"]<=C["max_episodes"] and counts["steps"]<=C["max_steps"]
        assert counts["archive_join"]==counts["archive_single"]<=C["archive_candidates"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=counts,pins=len(pins),
                                  parameter_updates=0,elapsed=time.perf_counter()-t))


if __name__=="__main__":
    main()
