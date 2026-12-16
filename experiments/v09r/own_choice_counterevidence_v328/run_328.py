
"""Teach the end-to-end chooser from its own outcomes, then test live corrections."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V327=HERE.parent/"reopen_on_evidence_v327"
sys.path.insert(0,str(V327))
import run_327 as old
from run_327 import (ACTIONS, Book as PriorBook, Trial as PriorTrial, Frame, Question,
                     batch, bits, digest, learn_natural, normalize, read, roots, rr, select,
                     shared_prefix, site, write)
from review_327 import actual, judges
from rfl_own_choice_feedback_v328 import Book, Fact, Own, alternatives

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
RECEIPTS=V327/"own_counterevidence1/receipts.json.gz"
MODES=("raw","pooled","veto","revise","coverage")
ARMS=("active","coverage")
PRIORITY=("raw","veto","pooled","coverage","revise","current")


def question(q):
    return Question(Frame(bits(q["frame"]["origin"]),bits(q["frame"]["now"])),q["action"])


def fact(r):
    return Fact(question(r["question"]),r["native"],r["alternative"],tuple(r["steps"]))


def recover(i,*args):
    ps,plan,tag,p,parent=old.recover(i,*args)
    path=old.OUT/"data"/f"{old.C['seed_start']+i}.json.gz"
    raw=read(path)
    assert (raw["initial"],raw["source_seed"])==(tag,parent)
    nominals=defaultdict(lambda:[0,0,0,0])
    trials={a:[] for a in old.ARMS}
    for e in raw["events"]:
        k,r=e["kind"],e.get("role")
        if k=="cycle":
            assert e["token"]==tag
            d=len(plan.layers)
        elif r in ("ordinary","diagnose_current"):
            learn_natural(nominals,e,old.frames(e,d))
        elif k=="reply":
            for t in e["trials"]:
                f=tuple(tuple(tuple(x) for x in mat) for mat in t["forecast"])
                trials[e["arm"]].append(PriorTrial(question(t["question"]),t["native"],
                                                  t["alternative"],tuple(t["steps"]),f))
        elif k=="drafts":
            specs=e["plans"]
            assert normalize(plan.spec())==specs["current"]
        elif k=="adopt":
            mode=e["decision"]["role"]
            if mode!="current":
                bank=PriorBook(nominals,trials["cover" if mode=="coverage" else "active"])
                plan=plan.add(old.Layer(mode,bank))
                assert normalize(plan.spec())==specs[mode]
                nominals=defaultdict(lambda:[0,0,0,0])
                trials={a:[] for a in old.ARMS}
            tag=e["chosen"]
    assert tag==raw["final"]
    z=next(e for e in reversed(raw["events"]) if e.get("role")=="held_installed")
    drive=old.Drive(z["case"],ps,plan,p)
    truth=rr(z).trace
    for t,s in enumerate(truth):
        assert drive.act(t,s.at.x,s.at.base,truth[:t])==s.at.action
    assert normalize(drive.route)==z["route"] and z["fork"]==drive.fork
    receipt=read(RECEIPTS)[i]
    assert (receipt["seed"],receipt["final"],receipt["source"],receipt["sha256"])==(
        raw["seed"],tag,str(path.relative_to(V327)),digest(path))
    imported=[]
    for r in receipt["records"]:
        assert r["source_roles"]==["panel_current","panel_learned"]
        assert r["is_final_scope"]==(r["token"]==tag)
        if r["is_final_scope"]:
            f=Fact(question(r["question"]),r["native"],r["altered"],tuple(r["steps"]))
            imported.append(Own(f,r["expected"],r["expected"]))
    real=tuple(Fact(t.question,t.native,t.alternative,t.steps) for t in trials["active"])
    return ps,Plan(plan),tag,p,nominals,real,tuple(imported),raw["seed"]


@dataclass(frozen=True)
class Layer:
    mode: str
    book: Book | None=None
    tick: int=-1
    forced: int=-1

    def spec(self):
        return dict(mode=self.mode,trial=len(self.book.tried) if self.book is not None else None,
                    own=len(self.book.own) if self.book is not None else None,tick=self.tick,forced=self.forced,
                    ordinary=sum(map(sum,self.book.nominal.values())) if self.book is not None else None)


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
            if L.mode=="scan" or (L.mode=="fixed" and L.tick!=t):
                continue
            s=site(self.root,t,x,a,trace[-1])
            o=self.origins.setdefault(i,s)
            belief=None
            if L.mode=="fixed":
                b=L.forced
            else:
                mode="revise" if L.mode=="coverage" else L.mode
                b,raw,guess,value,readings=L.book.decide(Frame(o,s),mode)
                r=readings[guess]
                belief=dict(raw_best=raw,guess=guess,value=value,raw=r.base,pooled=r.pooled,
                            corrected=r.revised,probe_roots=r.known,own_roots=r.own)
            assert b!=a
            talk.append(dict(layer=i,at=t,origin=o.tick,before=a,action=a if b is None else b,
                             belief=belief,reserved=b is not None))
            if b is not None:
                a=b
                occupied=True
                self.used.add(i)
        self.route.append(dict(prior=prev,free=free,seen=seen,talk=talk))
        return a


class Episode(old.Episode):
    def __init__(self,w,r,ps,plan,p):
        old.Session.__init__(self,w,old.Identity(),None)
        self.drive=Drive(r,ps,plan,p)


def execute(arena,e,r,ps,plan,p,role):
    ep=Episode(arena.specs[r],r,ps,plan,p)
    done=ep.finish()
    row=dict(kind="run",case=r,role=role,route=ep.drive.route,fork=ep.drive.fork,**asdict(done))
    e.append(row)
    return row


def observed(q,a,b):
    t=q.frame.now.tick
    shared_prefix(a,b,t)
    assert a["trace"][t]["at"]["action"]==q.frame.now.action!=q.action==b["trace"][t]["at"]["action"]
    return Fact(q,a["result"],b["result"],(len(a["trace"]),len(b["trace"])))


def bought(e,base,q,run,role):
    return observed(q,base,run(q.frame.now.tick,q.action,role))


def disconfirm(e,reference,old_fact,frames,books,branch,order):
    menu=alternatives(old_fact.q,frames,order)
    asks={a:{kind:books[a].ask(old_fact.q,m,a) for kind,m in menu.items()} for a in ARMS}
    r=reference["case"]
    e.append(dict(kind="question",root=r,original=asdict(old_fact),options={k:len(v) for k,v in menu.items()},
                  chosen={a:{k:dict(q=asdict(z[0]),judgment=z[1]) if z else None for k,z in ask.items()}
                          for a,ask in asks.items()}))
    unique={}
    for ask in asks.values():
        for item in ask.values():
            if item is None:
                continue
            q,_=item
            if q not in unique:
                t,b=q.frame.now.tick,q.action
                unique[q]=bought(e,reference,q,branch,f"branch_{t}_{b}")
    out={a:[] for a in ARMS}
    for a,ask in asks.items():
        for kind,z in ask.items():
            if z is None:
                continue
            q=z[0]
            reply=unique[q]
            out[a].append(reply)
            e.append(dict(kind="answer",arm=a,axis=kind,record=asdict(reply)))
    return out


def banks(arena,w,c):
    return tuple(roots(arena,k+1000*w,c["zones"],c[j]) for k,j in (
        (9820000,"ordinary_each"),(9920000,"probe_each"),(10020000,"self_each"),
        (10120000,"panel_each"),(10220000,"held_each")))


def study(arena,ps,anchor,tag,p,nom,tried,own,c,seed,run=execute):
    installed,token=anchor,tag
    events=[dict(kind="import",token=tag,matched_selected=len(own),matched_trials=len(tried),
                 selected_losses=sum(x.fact.direction<0 for x in own))]
    nominals=defaultdict(lambda:[0,0,0,0],{k:list(v) for k,v in nom.items()})
    drafts={a:list(tried) for a in ARMS}
    shared_trials=list(tried)
    selected=list(own)
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,probe,practice,panel,held=banks(arena,w,c)
        rng=Random(seed+100*w)
        depth=len(installed.layers)
        events.append(dict(kind="cycle",wave=w,world=world,token=token,
                           ordinary=ordinary,probe=probe,practice=practice,panel=panel,held=held))
        scan=installed.add(Layer("scan"))

        def run_base(r,role):
            z=run(arena,events,r,ps,scan,p,role)
            return z,old.frames(z,depth)

        def do(r,t,b,role):
            return run(arena,events,r,ps,installed.add(Layer("fixed",tick=t,forced=b)),p,role)

        for r in ordinary:
            z,points=run_base(r,"ordinary")
            learn_natural(nominals,z,points)
        for r in probe:
            z,points=run_base(r,"probe_base")
            if points:
                bank=Book(nominals,shared_trials)
                order=rng.sample(ACTIONS,len(ACTIONS))
                q=max((Question(f,b) for b in order for f in points if b!=f.now.action),
                      key=bank.coverage)
                reply=bought(events,z,q,lambda t,b,v:do(r,t,b,v),"probe_alt")
                events.append(dict(kind="probe_fact",record=asdict(reply)))
                shared_trials.append(reply)
                for a in ARMS:
                    drafts[a].append(reply)
            learn_natural(nominals,z,points)
        questions=0
        for r in practice:
            reference,points=run_base(r,"self_base")
            before=Book(nominals,drafts["active"],selected)
            own_run=run(arena,events,r,ps,installed.add(Layer("revise",before)),p,"self_chosen")
            move=actual(own_run,depth)
            if move is None:
                assert own_run["trace"]==reference["trace"] and own_run["result"]==reference["result"]
            else:
                f=next(f for f in points if f.now.tick==move["at"])
                assert f.origin.tick==move["origin"]
                q=Question(f,move["action"])
                reply=observed(q,reference,own_run)
                prediction=move["belief"]
                selected.append(Own(reply,prediction["raw"],prediction["value"]))
                books={a:Book(nominals,drafts[a],selected) for a in ARMS}
                post=books["active"].decide(f,"revise")[0]
                events.append(dict(kind="own_fact",record=asdict(selected[-1]),before=move["action"],
                                  after=post,asked=own_run["result"]!=3 and reply.direction<=0 and
                                  questions<c["disconfirm"]))
                if events[-1]["asked"]:
                    result=disconfirm(events,reference,reply,points,books,
                                       lambda t,b,v:do(r,t,b,v),rng.sample(ACTIONS,len(ACTIONS)))
                    questions+=1
                    for a in ARMS:
                        drafts[a].extend(result[a])
            learn_natural(nominals,reference,points)
        books={a:Book(nominals,drafts[a],selected) for a in ARMS}
        policies={"current":installed,**{m:installed.add(Layer(m,books["coverage" if m=="coverage" else "active"]))
                                        for m in MODES}}
        tags={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",tokens=tags,plans={m:z.spec() for m,z in policies.items()}))
        profiles,paid=batch(run,arena,events,ps,policies,p,panel,"panel_")
        chosen=select(profiles,paid,PRIORITY)
        role=chosen["role"]
        installed,token=policies[role],tags[role]
        if role!="current":
            nominals=defaultdict(lambda:[0,0,0,0])
            drafts={a:[] for a in ARMS}
            shared_trials=[]
            selected=[]
        events.append(dict(kind="adopt",decision=chosen,chosen=token))
        batch(run,arena,events,ps,dict(policies,installed=installed),p,held,"held_")
    counts=Counter()
    for z in events:
        if z["kind"]=="run":
            counts.update({z["role"]:1,"episodes":1,"steps":len(z["trace"])})
    return dict(initial=tag,final=token,worlds=arena.archive(),events=events,counts=counts)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in old.jobs()]


def life(job):
    i,n,*args=job
    ps,plan,tag,p,nom,tried,own,source=recover(i,*args)
    row=study(old.ChangingArena(n),ps,plan,tag,p,nom,tried,own,C,n)
    row.update(index=i,seed=n,source_seed=source)
    with (OUT/"data"/f"{n}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(row,f,separators=(",",":"),allow_nan=False)
    return row["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    counts,pins,code=Counter(),{},1
    try:
        for f in ("run1/exit.json","review1/exit.json","own1/exit.json"):
            assert json.loads((V327/f).read_bytes())["code"]==0
        last=json.loads((old.OUT/"start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(last["seeds"])
        pins={k:digest(REPO/k) for k in last["inputs"]}
        assert pins==last["inputs"]
        extra=[RECEIPTS,*(V327/f for f in ("run1/start.json","run1/exit.json","review1/exit.json")),
               *(old.OUT/"data"/f"{old.C['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/f for f in ("run_328.py","test_328.py","MODEL.md","contract.json")),
               REPO/"src/rfl_own_choice_feedback_v328/__init__.py"]
        pins.update((str(q.relative_to(REPO)),digest(q)) for q in extra)
        write(OUT/"start.json",dict(contract=C,seeds=[list(j[:2]) for j in work],inputs=pins))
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
        write(OUT/"exit.json",dict(code=code,totals=counts,pins=len(pins),
                                  parameter_updates=0,elapsed=time.perf_counter()-t))


if __name__=="__main__":
    main()
