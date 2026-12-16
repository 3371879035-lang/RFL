
"""Learn and actually test different continuations of the same observed response."""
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

HERE = Path(__file__).resolve().parent
V325 = HERE.parent/"response_crossover_v325"
sys.path.insert(0, str(V325))
import run_325 as old
from run_325 import (ACTIONS, CHANGE_FOLLOW, DIRECT, KEEP, OBSERVE, Entry, Fact, Follow,
                     Identity, Learned, Model, Next, Rehearsal, Session, Site, Tail, Want,
                     ChangingArena, answer, allocate, batch, bits, decision, digest, normalize,
                     read, response, roots, rr, select, shared_prefix, visited, want, write)
from rfl_duel_followup_v326 import Book, Trio

REPO = HERE.parents[2]
C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"
ARMS = ("duel", "coverage")
MODES = ("duel", "marginal", "masked", "coverage", "first_only", "direct")
PRIORITY = ("direct","first_only","marginal","masked","coverage","duel","current")


def next_from(n):
    return Next(bits(n["site"]),n["first"],tuple(n["feedback"]),tuple(n["current"]),n["normal"])


def follow_from(f):
    return Follow(next_from(f["next"]),f["second"],f["base"],f["altered"],tuple(f["steps"]))


def recover(i,*args):
    ps,plan,tag,p,v,f,parent = old.recover(i,*args)
    raw = read(V325/"run1/data"/f"{old.C['seed_start']+i}.json.gz")
    assert (raw["initial"],raw["source_seed"]) == (tag,parent)
    m = Model(v,f)
    tails = []
    for z in raw["events"]:
        k, role = z["kind"], z.get("role")
        if k == "cycle":
            assert z["token"] == tag
            depth = len(plan.layers)
            rehearsal = []
        elif role in ("ordinary","diagnose_current"):
            m.learn(visited(z,depth))
        elif k == "tail_fact":
            tails.append(follow_from(z["record"]))
        elif k == "first_fact":
            m.hear(answer(z["fact"]))
        elif k == "rehearsal":
            a = z["body"]
            rehearsal.append(Rehearsal(bits(a["site"]),a["proposal"],tuple(a["results"]),tuple(a["steps"])))
        elif k == "drafts":
            plans = z["plans"]
            assert normalize(plan.spec()) == plans["current"]
            learned = Learned(m.view,Tail(tails),Entry(rehearsal))
        elif k == "adopt":
            role = z["decision"]["role"]
            if role != "current":
                plan = plan.add(old.Layer(role,learned))
                assert normalize(plan.spec()) == plans[role]
                m,tails = Model(),[]
            tag = z["chosen"]
    assert tag == raw["final"]
    q = next(z for z in reversed(raw["events"]) if z.get("role")=="held_installed")
    d = old.Drive(q["case"],ps,plan,p)
    trace = rr(q).trace
    assert all(d.act(j,x.at.x,x.at.base,trace[:j])==x.at.action for j,x in enumerate(trace))
    assert normalize(d.route)==q["route"]
    return ps,Plan(plan),tag,p,tuple(m.visits.values()),tuple(m.facts.values()),tuple(tails),raw["seed"]


@dataclass(frozen=True)
class Brain:
    first: object
    books: dict
    entry: object

    def propose(self,s):
        return Learned(self.first,None,None).propose(s)

    def read(self,n,mode):
        if mode=="first_only":
            return None,None
        return self.books["coverage" if mode=="coverage" else "duel"].read(
            n,mode if mode in ("marginal","masked") else "live")

    def spec(self):
        return dict(ordinary=len(self.first.visits),pairs=len(self.first.facts),
                    tails={k:len(b.rows) for k,b in self.books.items()},
                    duels={k:len(b.trials) for k,b in self.books.items()},practice=len(self.entry.rows))


@dataclass(frozen=True)
class Layer:
    mode: str
    brain: Brain | None = None
    first_tick: int = -1
    first_action: int = -1
    next_action: int = -1
    rehearsal: int = -1

    def spec(self):
        return dict(mode=self.mode, brain=self.brain.spec() if self.brain is not None else None,
                    first_tick=self.first_tick,first_action=self.first_action,
                    next_action=self.next_action,rehearsal=self.rehearsal)


@dataclass(frozen=True)
class Plan:
    prior: object
    layers: tuple = ()

    def add(self,layer):
        return Plan(self.prior,(*self.layers,layer))

    def spec(self):
        return dict(prior=self.prior.spec(),layers=[x.spec() for x in self.layers])


class Drive:
    def __init__(self,root,ps,plan,p):
        self.root = root
        self.old = old.Drive(root,ps,plan.prior,p)
        self.layers = plan.layers
        self.used = set()
        self.pending = {}
        self.route = []

    @property
    def fork(self):
        d = self
        while hasattr(d,"old"):
            d = d.old
        return d.base.base.base.core.fork

    def act(self,t,x,base,trace):
        a = self.old.act(t,x,base,trace)
        prior = self.old.route[-1]
        free = bool(t and x[-1] and not old.previous_reserved(prior["prior"])
                    and not any(s["reserved"] for s in prior["decisions"]))
        occupied = not free
        decisions,seen = [],[]
        for i,L in enumerate(self.layers):
            if (head := self.pending.pop(i,None)) is not None:
                s,c = head
                assert s.tick+1==t and trace[-1].at.action==c
                n = Next(s,c,response(trace[-1]),tuple(x),a)
                proposal,belief = None,None
                if not occupied:
                    if L.mode=="fixed":
                        proposal=L.next_action
                    else:
                        proposal,belief=L.brain.read(n,"marginal" if L.mode=="practice" else L.mode)
                b = a if proposal is None else proposal
                decisions.append(dict(layer=i,phase="tail",at=t,opened=not occupied,first=c,
                                      feedback=n.feedback,current=n.current,prior=a,action=b,
                                      belief=belief,reserved=b!=a))
                occupied |= b!=a
                a = b
                continue
            if i in self.used or occupied:
                continue
            seen.append((i,a))
            if t>=13 or L.mode=="observe" or (L.mode=="fixed" and t!=L.first_tick):
                continue
            f = trace[-1]
            s = Site(self.root,t,(*f.at.x,f.at.action,*response(f)),tuple(x),a)
            if L.mode=="fixed":
                q = L.first_action
                m = (OBSERVE if q==a else CHANGE_FOLLOW) if L.next_action!=-1 else DIRECT
            else:
                q = L.brain.propose(s)
                if L.mode=="scout":
                    decisions.append(dict(layer=i,phase="proposal",at=t,site=asdict(s),trail=q,reserved=False))
                    self.used.add(i)
                    continue
                m = L.rehearsal if L.mode=="practice" else L.brain.entry.pick(s,q,L.mode)[0]
            b = q if m in (DIRECT,CHANGE_FOLLOW) else a
            if m in (OBSERVE,CHANGE_FOLLOW):
                self.pending[i] = s,b
            occupied = m!=KEEP
            decisions.append(dict(layer=i,phase="entry",at=t,site=asdict(s),proposal=q,
                                  program=m,prior=a,action=b,reserved=occupied))
            a = b
            self.used.add(i)
        self.route.append(dict(prior=prior,free=free,seen=seen,decisions=decisions))
        return a


class Episode(Session):
    def __init__(self,w,r,ps,plan,p):
        super().__init__(w,Identity(),None)
        self.drive = Drive(r,ps,plan,p)

    def inspect(self):
        z = super().inspect()
        if z is not None:
            s,j = z
            return replace(s,action=self.drive.act(s.t,s.x,s.base,self.trace)),j
        return None


def execute(arena,e,r,ps,plan,p,role):
    ep = Episode(arena.specs[r],r,ps,plan,p)
    finished = ep.finish()
    row = dict(kind="run",case=r,role=role,route=ep.drive.route,fork=ep.drive.fork,**asdict(finished))
    e.append(row)
    return row


def banks(arena,w,c):
    return tuple(roots(arena,o+1000*w,c["zones"],c[m]) for o,m in (
        (8920000,"ordinary_each"),(9020000,"diagnostic_each"),(9120000,"practice_each"),
        (9220000,"panel_each"),(9320000,"held_each")))


def collect(n,base,book,e,branch,source,order):
    choices = {a:book[a].question(n,a,order) for a in ARMS}
    before = {a:book[a].read(n,"live")[0] for a in ARMS}
    modes = {m:book["duel"].read(n,m)[0] for m in ("live","marginal","masked")}
    e.append(dict(kind="question",at=asdict(n),asks=choices,previous=before,
                  readings=modes,source=source))
    # The second arm may ask the exact same action from the exact same state
    # and trajectory prefix. Charge both arms for the full path while storing
    # the single physical execution and its provenance, not two observations.
    runs = {b:branch(b) for b in sorted({b for actions,_ in choices.values() for b in actions})}
    t = n.site.tick+1
    for b,q in runs.items():
        shared_prefix(base,q,t)
        assert q["trace"][t-1]["at"]["action"]==n.first and q["trace"][t]["at"]["action"]==b
    out = {}
    for a,(pair,_) in choices.items():
        paths = (base,*(runs[b] for b in pair))
        out[a] = Trio(n,pair,tuple(q["result"] for q in paths),tuple(len(q["trace"]) for q in paths))
        e.append(dict(kind="duel",arm=a,record=asdict(out[a]),natural_role=base["role"],
                      branches=tuple(q["role"] for q in paths[1:])))
    return out


def study(arena,ps,anchor,tag,p,v,f,prior,c,seed,run=execute):
    installed,token = anchor,tag
    memory = Model(v,f)
    trials = {a:[] for a in ARMS}
    events=[]
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,diagnostic,practice,panel,held = banks(arena,w,c)
        depth = len(installed.layers)
        rng = Random(seed+100*w)
        events.append(dict(kind="cycle",wave=w,world=world,token=token,ordinary=ordinary,
                           diagnostic=diagnostic,practice=practice,panel=panel,held=held))
        obs = installed.add(Layer("observe"))
        for r in ordinary:
            z=run(arena,events,r,ps,obs,p,"ordinary")
            memory.learn(visited(z,depth))
        scout = installed.add(Layer("scout",Brain(memory.view,{},Entry())))
        pool,candidates = {},[]
        for r in diagnostic:
            z = run(arena,events,r,ps,scout,p,"diagnose_current")
            pool[r] = z
            if (q := want(z,depth)) is not None:
                candidates.append(q)
        schedule = allocate(scout.layers[-1].brain.first,tuple(candidates),c["planned"])["coverage"]
        selected = {q.want.site.root for q in schedule}
        events.append(dict(kind="scheduled",questions=[asdict(q.want) for q in schedule]))
        for z in pool.values():
            memory.learn(visited(z,depth))
        failures = [r for r,z in pool.items() if r not in selected and z["result"]!=3 and visited(z,depth)]
        rng.shuffle(failures)
        books = {a:Book(prior,trials[a]) for a in ARMS}

        def family(q,label,alter):
            s,b=q.site,q.trial
            a=pool[s.root]
            def do(c,r,role):
                return run(arena,events,s.root,ps,installed.add(
                    Layer("fixed",first_tick=s.tick,first_action=c,next_action=r)),p,role)
            base=a
            if alter:
                base=do(b,-1,"first_trial")
                shared_prefix(a,base,s.tick)
                assert (a["trace"][s.tick]["at"]["action"],base["trace"][s.tick]["at"]["action"])==(s.action,b)
                f0=Fact(s,b,a["result"],base["result"],(len(a["trace"]),len(base["trace"])))
                memory.hear(f0)
                events.append(dict(kind="first_fact",source=label,fact=asdict(f0)))
            n=old.tailstate(base,depth,s)
            if n is None:
                events.append(dict(kind="no_question",root=s.root,at=s.tick,source=label,changed_first=alter))
                return
            ask=collect(n,base,books,events,lambda r:do(n.first,r,f"probe_{r}"),
                        label,rng.sample(ACTIONS,len(ACTIONS)))
            for a,z in ask.items():
                trials[a].append(z)
                books[a]=Book(prior,trials[a])
            events.append(dict(kind="answer",root=s.root,at=n.site.tick,
                               recommended={a:books[a].read(n,"live")[0] for a in ARMS}))

        for i,q in enumerate(schedule):
            family(q.want,"scheduled",i%2==0)
        for i,r in enumerate(failures[:c["failed"]]):
            ss=tuple(v.site for v in visited(pool[r],depth))
            q=memory.view.at_failure(ss,rng.sample(ACTIONS,len(ACTIONS)))
            family(q.want,"after_failure",i%2==1)

        # Common entry gate from a separate four-recipe practice bank. Use the
        # marginal continuation during practice rather than tuning entry in
        # favor of the newly proposed head.
        brain=Brain(memory.view,books,Entry())
        rehearsal=[]
        for r in practice:
            paths=[run(arena,events,r,ps,installed.add(Layer("practice",brain,rehearsal=m)),
                       p,f"practice_{m}") for m in range(4)]
            marks=[decision(z,depth,"entry") for z in paths]
            if marks[0] is None:
                assert all(m is None for m in marks) and all(z["trace"]==paths[0]["trace"] for z in paths)
                continue
            s=bits(marks[0]["site"])
            b=marks[0]["proposal"]
            assert all((bits(m["site"]),m["proposal"],m["program"])==(s,b,i) for i,m in enumerate(marks))
            for z in paths[1:]:
                shared_prefix(paths[0],z,s.tick)
            row=Rehearsal(s,b,tuple(z["result"] for z in paths),tuple(len(z["trace"]) for z in paths))
            rehearsal.append(row)
            events.append(dict(kind="rehearsal",body=asdict(row)))
        complete=Brain(brain.first,books,Entry(rehearsal))
        drafts={"current":installed,**{m:installed.add(Layer(m,complete)) for m in MODES}}
        tags={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        events.append(dict(kind="drafts",tokens=tags,plans={m:z.spec() for m,z in drafts.items()}))
        delivered,paid=batch(run,arena,events,ps,drafts,p,panel,"panel_")
        chosen=select(delivered,paid,PRIORITY)
        role=chosen["role"]
        installed,token=drafts[role],tags[role]
        if role!="current":
            # Cross-context links are scoped to the actual installed
            # continuation; keep all historical receipts in the event archive.
            memory,prior,trials=Model(),(),{a:[] for a in ARMS}
        events.append(dict(kind="adopt",decision=chosen,chosen=token))
        batch(run,arena,events,ps,dict(drafts,installed=installed),p,held,"held_")
    counts=Counter()
    for z in events:
        if z["kind"]=="run":
            counts.update({z["role"]:1,"episodes":1,"steps":len(z["trace"])})
    return dict(initial=tag,final=token,worlds=arena.archive(),events=events,counts=counts)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in old.jobs()]


def life(job):
    i,n,*args=job
    ps,base,tag,p,v,f,prior,seed=recover(i,*args)
    z=study(ChangingArena(n),ps,base,tag,p,v,f,prior,C,n)
    z.update(index=i,seed=n,source_seed=seed)
    with (OUT/"data"/f"{n}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as stream:
            json.dump(z,stream,separators=(",",":"),allow_nan=False)
    return z["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    t=time.perf_counter()
    counts,pins,code=Counter(),{},1
    try:
        for k in ("run1/exit.json","review1/exit.json","process1/exit.json","diagnose1/exit.json"):
            assert json.loads((V325/k).read_bytes())["code"]==0
        last=json.loads((V325/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(last["seeds"])
        pins={k:digest(REPO/k) for k in last["inputs"]}
        assert pins==last["inputs"]
        extra=[*(V325/k for k in ("run1/start.json","run1/exit.json","review1/exit.json")),
               *(V325/"run1/data"/f"{old.C['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/k for k in ("run_326.py","test_326.py","MODEL.md","contract.json")),
               REPO/"src/rfl_duel_followup_v326/__init__.py"]
        pins.update((str(q.relative_to(REPO)),digest(q)) for q in extra)
        write(OUT/"start.json",dict(seeds=[list(j[:2]) for j in work],contract=C,inputs=pins))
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
        write(OUT/"exit.json",dict(code=code,totals=counts,pins=len(pins),parameter_updates=0,
                                   elapsed=time.perf_counter()-t))


if __name__=="__main__":
    main()
