"""Observe a real intervention and let that observation (not the guess) choose the next move."""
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
REPO = HERE.parents[2]
V319 = HERE.parent/"disagreement_scope_v319"
sys.path.insert(0, str(V319))
from run_319 import (C as C319, Drive as OldDrive, Layer as OldLayer, Choice, ScopeReader,
                     ChangingArena, H, digest, effect, jobs as jobs_319, normalize, read,
                     recover as recover_318, roots, rr, select, tested, write)
from run_318 import Reader, Session, Identity, proposal
from rfl_late_action_generation_v318 import Effect
from rfl_live_probe_v320 import ACTIONS, Answer, Direct, Memory, Offer, response

C = json.loads((HERE/"contract.json").read_bytes())
OUT = HERE/"run1"
ARMS = ("active", "coverage")
MODES = ("live", "matched", "commit", "direct", "coverage")


def data(row):
    return Effect(row["root"],tuple(row["frame"]),row["action"],row["before"],row["after"])


def recover(i, *args):
    ps, prior, token, proposed, book, support, source = recover_318(i,*args)
    prior_run = read(V319/"run1/data"/f"{C319['seed_start']+i}.json.gz")
    assert (prior_run["initial"],prior_run["source_seed"]) == (token,source)
    models = {a:ScopeReader(support) for a in ARMS}
    for event in prior_run["events"]:
        k = event["kind"]
        role = event.get("role")
        if k == "cycle":
            assert token == event["token"]
            depth = len(prior.layers)
            dev = {}
        elif role == "dev_base":
            dev[event["case"]] = event
        elif role == "dev_old":
            v = tested(dev[event["case"]],event,depth)
            if v:
                row,b = v
                book[row.key] = row
                for m in ARMS:
                    models[m].add(effect(row,b))
        elif k == "seed_answer":
            for m in ARMS:
                models[m].add(data(event["fact"]))
        elif k == "question":
            arm = event["arm"]
        elif k == "answer":
            models[arm].add(data(event["fact"]))
        elif k == "freeze":
            readers = {m:ScopeReader(models[m].rows) for m in ARMS}
            readers["nearest"] = Reader(models["active"].rows,C319["neighbors"])
            old = Choice(**event["old"])
            assert event["records"] == {m:len(r.rows) for m,r in readers.items()}
        elif k == "drafts":
            descriptors = event["plans"]
            assert descriptors["current"] == prior.spec()
        elif k == "adopt":
            m = event["decision"]["role"]
            if m != "current":
                entry = Choice(**descriptors[m]["layers"][-1]["entry"])
                prior = prior.add(OldLayer(entry,old,readers[m]))
                assert prior.spec() == descriptors[m]
                book.clear()
                models = {a:ScopeReader(()) for a in ARMS}
            token = event["chosen"]
    assert prior_run["final"] == token
    truth = next(row for row in reversed(prior_run["events"]) if row.get("role")=="held_installed")
    driver = OldDrive(ps,prior,proposed)
    tape = rr(truth).trace
    assert all(driver.act(t,s.at.x,s.at.base,tape[:t]) == s.at.action for t,s in enumerate(tape))
    assert normalize(driver.route) == truth["route"]
    return ps, Plan(prior), token, proposed, prior_run["seed"]


@dataclass(frozen=True)
class Layer:
    mode: str
    reader: object = None
    force: Offer | None = None

    def spec(self):
        return dict(mode=self.mode, direct=len(self.reader.direct) if self.reader is not None else 0,
                    questions=len(self.reader.replies) if self.reader is not None else 0,
                    force=asdict(self.force) if self.force is not None else None)


@dataclass(frozen=True)
class Plan:
    prior: object
    layers: tuple = ()

    def add(self, layer):
        return Plan(self.prior,(*self.layers,layer))

    def spec(self):
        return dict(prior=self.prior.spec(),layers=[d.spec() for d in self.layers])


class Drive:
    def __init__(self, ps, plan, proposed):
        self.old = OldDrive(ps,plan.prior,proposed)
        self.proposed = proposed
        self.layers = plan.layers
        self.seen = [0]*len(self.layers)
        self.pending = {}
        self.route = []

    def act(self,t,x,base,trace):
        a = self.old.act(t,x,base,trace)
        s = self.old.route[-1]
        occupied = any(s[k] for k in ("pulses","timed","edits","changes"))
        moves = []
        for i,L in enumerate(self.layers):
            if i in self.pending:
                at,frame,q = self.pending.pop(i)
                assert at+1 == t
                o = response(trace[-1])
                opened = not occupied and bool(x[-1])
                b, values = None, None
                if opened:
                    if L.mode in ("script","matched","commit"):
                        b = q.commit
                    else:
                        b, values = L.reader.read(frame,q,o)
                actual = a if b is None else b
                moves.append(dict(layer=i,stage="answer",t=t,probe=q.action,reply=o,
                                  open=opened,advice=b,blind=q.commit,values=values,
                                  prior=a,action=actual))
                occupied |= actual != a
                a = actual
                continue
            if occupied or not x[-1] or t>=H-1 or self.seen[i]>C["entry_slot"]:
                continue
            old = proposal(self.proposed,x,s["intents"],a)
            if old is None or old == a:
                continue
            n = self.seen[i]
            self.seen[i] += 1
            if n != C["entry_slot"]:
                continue
            frame = (*x,a,old)
            if L.mode == "observe":
                q = Offer()
            elif L.mode == "script":
                q = L.force
            else:
                q = L.reader.decide(frame,L.mode)
            moves.append(dict(layer=i,stage="entry",t=t,frame=frame,offer=asdict(q)))
            if q.mode == "ask":
                self.pending[i] = (t,frame,q)
            if q.mode != "keep":
                assert q.action in ACTIONS and q.action != a
                a = q.action
                occupied = True
        self.route.append(dict(prior=s,moves=moves))
        return a


class Episode(Session):
    def __init__(self,spec,ps,plan,proposed):
        super().__init__(spec,Identity(),None)
        self.drive = Drive(ps,plan,proposed)

    def inspect(self):
        s = super().inspect()
        if s is not None:
            at,j = s
            return replace(at,action=self.drive.act(at.t,at.x,at.base,self.trace)),j
        return None


def execute(arena,events,r,ps,plan,proposed,role):
    e = Episode(arena.specs[r],ps,plan,proposed)
    result = asdict(e.finish())
    z = dict(kind="run",case=r,role=role,route=e.drive.route,
             fork=e.drive.old.base.base.base.core.fork,**result)
    events.append(z)
    return z


def hit(row,depth,stage):
    return next((s for r in row["route"] for s in r["moves"]
                 if s["layer"]==depth and s["stage"]==stage),None)


def shared_prefix(a,b,t):
    x,y = a["trace"],b["trace"]
    assert a["case"]==b["case"] and x[:t]==y[:t] and x[t]["at"]["x"]==y[t]["at"]["x"]


def direct_fact(a,b,i,action):
    u,v = hit(a,i,"entry"),hit(b,i,"entry")
    assert v is not None and (v["frame"],v["t"]) == (u["frame"],u["t"])
    t = u["t"]
    shared_prefix(a,b,t)
    assert a["trace"][t]["at"]["action"] == u["frame"][-2] and b["trace"][t]["at"]["action"] == action
    return Direct(a["case"],tuple(u["frame"]),action,a["result"],b["result"])


def query(run,arena,e,r,ps,plan,p,base,q,role):
    depth = len(plan.layers)
    def enact(b,n):
        return run(arena,e,r,ps,plan.add(Layer("script",force=Offer("ask",q,b))),p,role+n)

    a = enact(None,"_only")
    start = direct_fact(base,a,depth,q)
    y = hit(a,depth,"answer")
    trial, paid = None, len(a["trace"])
    runs = 1
    if y is not None and y["open"]:
        t = y["t"]
        assert t==hit(a,depth,"entry")["t"]+1
        assert tuple(y["reply"]) == response(a["trace"][t-1])
        b0 = a["trace"][t]["at"]["action"]
        trial = [None]*len(ACTIONS)
        for b in ACTIONS:
            if b==b0:
                z=a
            else:
                z=enact(b,f"_child{b}")
                shared_prefix(a,z,t)
                assert z["trace"][t]["at"]["action"]==b
                ans=hit(z,depth,"answer")
                assert ans["open"] and ans["reply"]==y["reply"] and ans["t"]==t
                paid+=len(z["trace"])
                runs+=1
            trial[b]=z["result"]
    ans=Answer(r,start.frame,q,tuple(y["reply"]) if trial is not None else None,
               start.reference,start.result,tuple(trial) if trial is not None else None)
    return ans,paid,runs


def banks(arena,w,c):
    return tuple(roots(arena,b+1000*w,c["zones"],c[k]) for b,k in (
        (5920000,"ordinary_each"),(6020000,"development_each"),
        (6120000,"panel_each"),(6220000,"held_each")))


def batch(run,arena,e,ps,plans,proposed,items,label):
    results,paid = {},{}
    for name,plan in plans.items():
        z = [run(arena,e,r,ps,plan,proposed,label+name) for r in items]
        results[name] = tuple(v["result"] for v in z)
        paid[name] = sum(len(v["trace"]) for v in z)
    return results,paid


def study(arena,ps,anchor,token,proposed,c,seed,run=execute):
    installed,initial = anchor,token
    e = []
    models = {m:Memory() for m in ARMS}
    for w,world in enumerate(c["worlds"]):
        arena.set_world(world)
        ordinary,dev,panel,held = banks(arena,w,c)
        e.append(dict(kind="cycle",wave=w,world=world,token=token,
                      ordinary=ordinary,dev=dev,panel=panel,held=held))
        depth=len(installed.layers)
        for r in ordinary:
            run(arena,e,r,ps,installed,proposed,"ordinary")
        basis,pool={},[]
        for r in dev:
            a=run(arena,e,r,ps,installed.add(Layer("observe")),proposed,"dev_current")
            where=hit(a,depth,"entry")
            if where is None:
                continue
            b=where["frame"][-1]
            old=installed.add(Layer("script",force=Offer("act",b)))
            f=run(arena,e,r,ps,old,proposed,"dev_old")
            row=direct_fact(a,f,depth,b)
            for m in ARMS:
                models[m].add_direct(row)
            if a["result"]!=3 or f["result"]!=3:
                pool.append(row)
                basis[r]=a
        rng=Random(seed+100*w)
        rng.shuffle(pool)
        n=min(len(pool)//2,c["shared_queries"])
        pending=pool[n:n+c["arm_queries"]]
        e.append(dict(kind="questions",eligible=len(pool),shared=[q.root for q in pool[:n]],
                      compared=[q.root for q in pending]))
        for row in pool[:n]:
            order=rng.sample(ACTIONS,len(ACTIONS))
            q=models["coverage"].view.question(row.frame,order,False)
            e.append(dict(kind="request",arm="shared",root=row.root,offer=asdict(q),physical=True))
            z,cost,count=query(run,arena,e,row.root,ps,installed,proposed,basis[row.root],q.action,"seed")
            for m in ARMS:
                models[m].hear(z)
            e.append(dict(kind="receipt",arm="shared",fact=asdict(z),steps=cost,runs=count))
        for row in pending:
            order=rng.sample(ACTIONS,len(ACTIONS))
            done={}
            for m in ARMS:
                q=models[m].view.question(row.frame,order,m=="active")
                fresh=q.action not in done
                e.append(dict(kind="request",arm=m,root=row.root,offer=asdict(q),physical=fresh))
                if fresh:
                    done[q.action]=query(run,arena,e,row.root,ps,installed,proposed,
                                         basis[row.root],q.action,"inquiry_"+m)
                z,cost,count=done[q.action]
                models[m].hear(z)
                e.append(dict(kind="receipt",arm=m,fact=asdict(z),steps=cost,runs=count))
        g,h = (models[m].view for m in ARMS)
        plans={"current":installed,**{m:installed.add(Layer(m,h if m=="coverage" else g)) for m in MODES}}
        names={"current":token,**{m:f"{seed}:{w}:{m}" for m in MODES}}
        e.append(dict(kind="drafts",tokens=names,plans={m:p.spec() for m,p in plans.items()}))
        goals,paid=batch(run,arena,e,ps,plans,proposed,panel,"panel_")
        choice=select(goals,paid,("matched","commit","direct","coverage","live","current"))
        m=choice["role"]
        installed,token=plans[m],names[m]
        if m!="current":
            models={a:Memory() for a in ARMS}
        e.append(dict(kind="adopt",decision=choice,chosen=token))
        batch(run,arena,e,ps,dict(current=plans["current"],**{m:plans[m] for m in MODES},
                                 installed=installed),proposed,held,"held_")
    counts=Counter()
    for z in e:
        if z["kind"]=="run":
            counts.update({z["role"]:1,"episodes":1,"steps":len(z["trace"])})
    return dict(events=e,worlds=arena.archive(),counts=counts,initial=initial,final=token)


def jobs():
    return [(i,C["seed_start"]+i,*a) for i,_,*a in jobs_319()]


def life(job):
    i,s,*a=job
    ps,plan,tag,proposed,parent=recover(i,*a)
    row=study(ChangingArena(s),ps,plan,tag,proposed,C,s)
    row.update(index=i,seed=s,source_seed=parent)
    with (OUT/"data"/f"{s}.json.gz").open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(row,f,separators=(",",":"),allow_nan=False)
    return row["counts"]


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    start=time.perf_counter()
    pins,totals,code={},Counter(),1
    try:
        for q in ("run1/exit.json","review_launch2/exit.json"):
            assert json.loads((V319/q).read_bytes())["code"]==0
        source=json.loads((V319/"run1/start.json").read_bytes())
        work=jobs()
        assert len(work)==C["life_count"]==len(source["seeds"])
        pins={k:digest(REPO/k) for k in source["inputs"]}
        assert pins==source["inputs"]
        paths=[*(V319/p for p in ("run1/start.json","run1/exit.json","review_launch2/exit.json")),
               *(V319/"run1/data"/f"{C319['seed_start']+i}.json.gz" for i,*_ in work),
               *(HERE/p for p in ("run_320.py","test_320.py","MODEL.md","contract.json")),
               REPO/"src/rfl_live_probe_v320/__init__.py"]
        pins.update((str(p.relative_to(REPO)),digest(p)) for p in paths)
        write(OUT/"start.json",dict(contract=C,inputs=pins,seeds=[list(w[:2]) for w in work]))
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,c in zip(work,pool.map(life,work),strict=True):
                totals.update(c)
                print(j[1],c["episodes"],c["steps"],flush=True)
        assert totals["episodes"]<=C["max_episodes"] and totals["steps"]<=C["max_steps"]
        assert all(digest(REPO/k)==v for k,v in pins.items())
        code=0
    except Exception:
        (OUT/"failure.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write(OUT/"exit.json",dict(code=code,totals=totals,pins=len(pins),
                                   seconds=time.perf_counter()-start,parameter_updates=0))


if __name__=="__main__":
    main()

