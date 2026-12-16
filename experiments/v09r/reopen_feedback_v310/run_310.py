"""When actual later alternatives fail, train real earlier causal openings."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass,replace
from pathlib import Path
from random import Random
import gzip
import json
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
V309=HERE.parent/"on_policy_feedback_v309"
sys.path.insert(0,str(V309))
from run_309 import (C as OLD309,OLD308,OLD307,OLD,V308,V307,V306,V301,ChangingArena,
                     Identity,Drive,Revised,Contrast,Credit,reconstruct,decode,inherit,
                     restore,roots,read,rr,digest,donor_book,normalize,select,write,view)
from run_308 import Controller
from rfl_question_relocation import PASS,MENU,EntryCredit,entry_view,allocate,missing
from arena import Session

C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"


class RouteDrive(Drive):
    """Original controller, with a per-episode choice not to enter its own option."""
    def __init__(self,p):
        self.disabled=False
        if isinstance(p,Controller):
            self.p=p
            self.origin=None
            self.parent=RouteDrive(p.parent)
            self.suffix=RouteDrive(p.suffix)
            self.plan=None
        else:
            super().__init__(p)

    def lookup(self,token):
        if isinstance(self.p,Controller):
            return self if self.p.token==token else self.parent.lookup(token)
        return None

    def act(self,t,x,base,prefix):
        if self.disabled:
            return self.parent.act(t,x,base,prefix)
        return super().act(t,x,base,prefix)

    def opening(self,t,e,mode):
        self.disabled=(mode==PASS)
        self.origin=None if self.disabled else (t,e["prior"],mode,e["goal"])
        return e["prior"] if self.disabled else mode


@dataclass(frozen=True)
class Reopen:
    parent: object
    credit: EntryCredit
    token: str


@dataclass(frozen=True)
class Cut:
    parent: object
    tick: int
    token: str
    kind: str
    mode: int


class Runtime:
    def __init__(self,p):
        self.p=p
        if isinstance(p,(Cut,Reopen,Revised)):
            self.parent=Runtime(p.parent)
        else:
            self.old=RouteDrive(p)

    def lookup(self,token):
        if isinstance(self.p,(Cut,Reopen,Revised)):
            return self.parent.lookup(token)
        return self.old.lookup(token)

    def act(self,t,x,base,prefix):
        p=self.p
        if not isinstance(p,(Cut,Reopen,Revised)):
            return self.old.act(t,x,base,prefix)
        a,e=self.parent.act(t,x,base,prefix)
        if isinstance(p,Cut):
            if t!=p.tick:
                return a,e
            assert e and (e.get("kind"),e.get("token"))==(p.kind,p.token)
            if p.kind=="follow":
                return p.mode,dict(e,action=p.mode,cut=dict(kind=p.kind,choice=p.mode))
            b=self.lookup(e["token"]).opening(t,e,p.mode)
            return b,dict(e,action=b,mode=p.mode,cut=dict(kind=p.kind,choice=p.mode))
        if not e:
            return a,e
        if isinstance(p,Revised) and e.get("kind")=="follow":
            q=p.credit.read(view(e),a,e["goal"])
            if q is not None:
                proof=dict(token=p.token,proposal=a,action=q[0],receipt=q)
                return q[0],dict(e,action=q[0],revisions=(*e.get("revisions",()),proof))
        if isinstance(p,Reopen) and e.get("kind")=="entry":
            m=e.get("mode",a)
            x0=entry_view(x,prefix,e)
            q=p.credit.read(x0,m,e["goal"])
            if q is not None:
                n=q[0]
                b=self.lookup(e["token"]).opening(t,e,n)
                proof=dict(token=p.token,proposal=m,choice=n,action=b,receipt=q)
                return b,dict(e,action=b,mode=n,reopen=(*e.get("reopen",()),proof))
        return a,e


class Episode(Session):
    def __init__(self,spec,p):
        super().__init__(spec,Identity(),None)
        self.driver=Runtime(p)
        self.edits=[]

    def inspect(self):
        q=super().inspect()
        if q is None:
            return None
        at,job=q
        a,e=self.driver.act(at.t,at.x,at.base,self.trace)
        if e:
            self.edits.append(e)
        return replace(at,action=a),job


def execute(arena,events,r,p,role):
    e=Episode(arena.specs[r],p)
    row=dict(kind="run",role=role,case=r,**asdict(e.finish()),edits=e.edits)
    events.append(row)
    return row


def recover_309(current,proposal,token,prior):
    name=proposal.token
    memories=([],[])
    for e in prior["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            assert (e["current"],e["proposal"])==(token,name)
        elif k=="answer":
            for mode,mem in zip(("own","ordinary"),memories):
                for q in e["contrasts"][mode]:
                    mem.append(Contrast(q["root"],q["goal"],q["proposal"],q["tried"],tuple(q["view"]),
                                        q["reference"],q["outcome"]))
        elif k=="drafts":
            drafts={}
            for mode,mem in zip(("own","ordinary"),memories):
                credit=Credit(mem,OLD309["neighbors"])
                assert credit.describe()==e["models"][mode]
                drafts[mode]=Revised(proposal,credit,f"{prior['seed']}:{w}:{mode}")
                assert drafts[mode].token==e["tokens"][mode]
        elif k=="adopt":
            pick=e["decision"]["role"]
            if pick=="proposal":
                current,token=proposal,name
            elif pick in drafts:
                current=proposal=drafts[pick]
                token=name=current.token
                memories=([],[])
            assert token==e["chosen"]
    assert token==prior["final"]
    for role,p in (("held_installed",current),("held_own",drafts["own"])):
        raw=next(r for r in reversed(prior["events"]) if r.get("role")==role)
        trace=rr(raw).trace
        a=Runtime(p)
        assert all(a.act(j,z.at.x,z.at.base,trace[:j])[0]==z.at.action for j,z in enumerate(trace))
    return current,drafts["own"],token


def openings(raw,ordinary):
    if raw["result"]==3:
        return None
    failed=bool(ordinary["result"]&~raw["result"])
    wanted=ordinary["result"] if failed else 3
    root=raw["case"]
    trace=rr(raw).trace
    starts={}
    late=[]

    def record(e,typ,x,t):
        q=dict(kind=typ,tick=t,token=e["token"],proposal=e.get("mode",e["action"]),
               goal=e["goal"],base_action=e["prior"],wanted_alive=x[-1]&wanted)
        q["view"]=entry_view(x,trace[:t],e) if typ=="entry" else view(e)
        return q

    for e in raw["edits"]:
        k=e.get("kind")
        t=e["tick"]
        x=trace[t].at.x
        if k=="entry" and x[-1]&(wanted&~raw["result"]):
            starts[e["token"]]=record(e,k,x,t)
        if k=="follow" and e["token"] in starts and x[-1]&(wanted&~raw["result"]):
            # Both sites really occurred on the questioned program.
            late.append((record(e,k,x,t),starts[e["token"]]))
    if not starts:
        return None
    tail,entry=late[-1] if late else (None,next(reversed(starts.values())))
    return dict(root=root,wanted=wanted,reference_gap=failed,early=entry,late=tail)


def roots_for(available,count,seed):
    order=list(available)
    Random(seed).shuffle(order)
    order.sort(key=lambda r:available[r]["reference_gap"],reverse=True)
    return tuple(order[:count])


def trial(arena,events,proposal,raw,question,site,menu,role):
    t=site["tick"]
    root=question["root"]
    outcomes={}
    for a in menu:
        row=raw if a==site["proposal"] else execute(arena,events,root,
                     Cut(proposal,t,site["token"],site["kind"],a),role)
        assert row["trace"][:t]==raw["trace"][:t]
        expected=site["base_action"] if a==PASS else a
        assert row["trace"][t]["at"]["action"]==expected
        outcomes[a]=row["result"]
    reference=outcomes[site["proposal"]]
    rows=tuple(Contrast(root,site["goal"],site["proposal"],a,site["view"],reference,value)
               for a,value in outcomes.items() if a!=site["proposal"])
    return tuple(outcomes.values()),rows


def acquire(arena,events,proposal,raw,questions,c,seed,memory):
    order=roots_for(questions,c["question_roots"],seed)
    k=min(c["reopen_each"],len(order))
    events.append(dict(kind="questions",order=order,queries=tuple(questions[r] for r in order),
                       planned=order[:k],early_each=k))
    values={}
    for r in order:
        q=questions[r]
        if q["late"] is not None:
            y,rows=trial(arena,events,proposal,raw[r],q,q["late"],MENU[:4],"trial_late")
            memory["late"].extend(rows)
        else:
            y,rows=None,()
        values[r]=missing(q["wanted"],y)
        events.append(dict(kind="late_answer",root=r,outcomes=y,missing=values[r],rows=tuple(map(asdict,rows))))
    planned,adaptive=allocate(order,values,k)
    events.append(dict(kind="allocation",planned=planned,adaptive=adaptive))
    for r in dict.fromkeys((*planned,*adaptive)):
        q=questions[r]
        y,rows=trial(arena,events,proposal,raw[r],q,q["early"],MENU,"trial_early")
        lanes=tuple(l for l,b in (("planned",planned),("adaptive",adaptive)) if r in b)
        for l in lanes:
            memory[l].extend(rows)
        events.append(dict(kind="early_answer",root=r,outcomes=y,lanes=lanes,
                           missing=missing(q["wanted"],y),rows=tuple(map(asdict,rows))))


def batch(arena,events,roles,bank,tag):
    p={k:[] for k in roles}
    cost=Counter()
    for r in bank:
        for k,v in roles.items():
            z=execute(arena,events,r,v,tag+k)
            p[k].append(z["result"])
            cost[k]+=len(z["trace"])
    return {k:tuple(v) for k,v in p.items()},dict(cost)


def empty_memory():
    return {"late":[],"planned":[],"adaptive":[]}


def study(arena,initial,base,initial_name,seed,c):
    current,proposal=initial,base
    current_id,proposal_id=initial_name,base.token
    memory=empty_memory()
    events=[]
    for w,phase in enumerate(c["worlds"]):
        arena.set_world(phase)
        events.append(dict(kind="cycle",wave=w,world=phase,current=current_id,proposal=proposal_id))
        raw={}
        questions={}
        for r in roots(arena,2620000+1000*w,c["zones"],c["ordinary_each"]):
            a=execute(arena,events,r,current,"ordinary")
            b=a if current is proposal else execute(arena,events,r,proposal,"proposal_practice")
            raw[r]=b
            q=openings(b,a)
            if q:
                questions[r]=q
        acquire(arena,events,proposal,raw,questions,c,seed+w,memory)
        models=dict(late=Credit(memory["late"],c["neighbors"]),
                    planned=EntryCredit(memory["planned"],c["neighbors"]),
                    adaptive=EntryCredit(memory["adaptive"],c["neighbors"]))
        draft={k:(Revised if k=="late" else Reopen)(proposal,v,f"{seed}:{w}:{k}") for k,v in models.items()}
        roles={"current":current,"proposal":proposal,**draft}
        names={"current":current_id,"proposal":proposal_id,**{k:p.token for k,p in draft.items()}}
        events.append(dict(kind="models",choices=names,readouts={k:v.describe() for k,v in models.items()}))
        bank=roots(arena,2720000+1000*w,c["zones"],c["panel_each"])
        profiles,steps=batch(arena,events,roles,bank,"panel_")
        plan=["late","planned","adaptive"]
        Random(seed+w).shuffle(plan)
        d=select(profiles,steps,("proposal",*plan,"current"))
        pick=d["role"]
        current,current_id=roles[pick],names[pick]
        events.append(dict(kind="adopt",decision=d,chosen=current_id))
        held={"inherited":initial,"installed":current,"proposal":proposal,**draft}
        batch(arena,events,held,roots(arena,2820000+1000*w,c["zones"],c["held_each"]),"held_")
        if pick in draft:
            proposal,proposal_id=current,current_id
            memory=empty_memory()
    cost=Counter()
    for e in events:
        if e["kind"]=="run":
            cost.update({"episodes":1,"steps":len(e["trace"]),e["role"]:1})
    return dict(events=events,worlds=arena.archive(),counts=cost,final=current_id)


def life(job):
    i,s,source,meta,donor=job
    a=read(V306/"run1/data"/f"{OLD['seed_start']+i}.json.gz")
    b=read(V307/"run2/data"/f"{OLD307['seed_start']+i}.json.gz")
    c=read(V308/"run1/data"/f"{OLD308['seed_start']+i}.json.gz")
    d=read(V309/"run1/data"/f"{OLD309['seed_start']+i}.json.gz")
    assert d["source_seed"]==c["seed"] and c["source_seed"]==b["seed"] and b["previous_seed"]==a["seed"]
    p,_=inherit(a,source,meta,donor)
    suffix=restore(source,meta,OLD,donor)[1].backbone
    initial=decode(p,suffix,b["final"]["scope"])
    cur,proposal,tag=recover_309(*reconstruct(initial,suffix,b,c),d)
    z=study(ChangingArena(s),cur,proposal,tag,s,C)
    z.update(seed=s,index=i,source_seed=d["seed"])
    with (OUT/"data"/f"{s}.json.gz").open("xb") as f:
        with gzip.open(f,"wt",encoding="utf8",compresslevel=3) as g:
            json.dump(z,g,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    tick=time.perf_counter()
    code=1
    totals=Counter()
    pins={}
    try:
        for p in ("run1/exit.json","review_launch1/exit.json"):
            assert json.loads((V309/p).read_bytes())["code"]==0
        old=json.loads((V309/"run1/start.json").read_bytes())
        meta=json.loads((V306/"run1/start.json").read_bytes())
        catalog=json.loads((V301/"run1/start.json").read_bytes())["prior"]
        rows=meta["prior"][:C["life_count"]]
        assert len(rows)==len(old["seeds"])==C["life_count"]
        donors={k:donor_book(catalog,k) for k in {r["ancestor"] for r in rows}}
        files=[*(V309/p for p in ("run1/start.json","run1/exit.json","review_launch1/exit.json")),
               *(V309/"run1/data"/f"{OLD309['seed_start']+i}.json.gz" for i in range(len(rows))),
               *(HERE/p for p in ("run_310.py","test_310.py","contract.json","MODEL.md")),
               REPO/"src/rfl_question_relocation/__init__.py"]
        pins={p:digest(REPO/p) for p in old["inputs"]}
        assert pins==old["inputs"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in files)
        jobs=[(i,C["seed_start"]+i,meta["sources"][v["source"]],v,donors[v["ancestor"]]) for i,v in enumerate(rows)]
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(s[:2]) for s in jobs]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,s in zip(jobs,pool.map(life,jobs),strict=True):
                print(j[1],s["episodes"],s["steps"],flush=True)
                totals.update(s)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/p)==v for p,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,elapsed=time.perf_counter()-tick,
                                   parameter_updates=0,pins=len(pins)))


if __name__=="__main__":
    main()
