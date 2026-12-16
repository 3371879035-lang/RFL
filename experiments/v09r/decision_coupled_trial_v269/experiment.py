"""One finite new pursuit trial; only real receipts may move the deployed program."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import gzip
import hashlib
import json
import time

from questions import V268, Memory, choose, clone, code, without_answer
from applicability import suggest
from revision import Policy, V265, category, dlt, learn_receipts, plan

HERE = Path(__file__).resolve().parent
OUT = HERE / "run1"
C = json.loads((HERE / "contract.json").read_bytes())
ARMS = tuple(C["arms"])
ADAPTIVE = ARMS[:-1]
S = spec_from_file_location("pursuit_decision_v269", V268.parent / "continuing_revision_v266" / "engine.py")
G = module_from_spec(S)
S.loader.exec_module(G)
E, F, L, W = G.E, G.F, G.L, G.W


def source(i):
    return V265 / "run2/data" / f'{C["source_low"]+i}.json.gz'


def sources():
    for i in range(C["source_count"]):
        e = F.saved(source(i))
        if e["eligible"]:
            m = next((k for k in C["source_order"] if e["kept"][k]), None)
            if m:
                yield i, m


def phase(t):
    return "old" if t < C["switch_to_new"] else "shift" if t < C["return_to_old"] else "return"


def window(seed, layout, off, counts, initial, held=False):
    new = layout == "shift"
    name = ("v269-held-shift" if held else "v269-shift") if new else "train"
    odd = int(new)
    return G.batch(seed, name, off+odd, counts["ordinary"], off+100+odd,
                   counts["focal"], counts["attempts"], initial, new)


def play(tasks, initial, policies):
    return [dict(task=r["id"], results={m: G.play((r, world), initial, p) for m,p in policies.items()})
            for r, world in tasks]


def keep(played, name):
    d = [x for t in played for x in dlt(t["results"][name+"/before"]["req"],
                                        t["results"][name+"/candidate"]["req"])]
    return 1 in d and -1 not in d


def diagnose(r, done, packet, world, initial, actor, cycle):
    menu = packet["menu"]
    assert plan(done["chosen"]) == menu[0] and len(set(menu)) == 4 and world is not None
    grid = [dict(cell=0, strategy=menu[0], run=done)]
    for j, s in enumerate(menu[1:], 1):
        grid.append(dict(cell=j, strategy=s,
                         run=G.finish(r, world, initial, s, actor.id+f"/answer{j}")))
    return dict(id=r["id"], cycle=cycle, policy=actor.id, current=menu[0],
                atoms=r["point"]["atoms"], go=r["point"]["public"]["go"], grid=grid)


def case(i, style, rep):
    seed = C["seed_start"]+10*i+rep
    e = F.saved(source(i))
    if F.BANK is None:
        F.BANK = W.P.W.MapBank(W.P.MAPS)
        E.setup(W.P.W.DIR)
    base,_ = L.load_parent(i)
    proposal = e["methods"][style]["proposal"]
    macro, scope = tuple(e["macro"]), tuple(e["scope"])
    initial = E.Actor(base, scope, macro, proposal)
    assert e["source"] == base.identity and initial.identity == e["actor_id"][style+"_kept"]
    origin = Policy(initial.identity, macro)
    policies = {m: origin for m in ARMS}
    models = {m: Memory() for m in ADAPTIVE}
    history = {m: [] for m in ADAPTIVE}
    life = []
    for t in range(C["cycles"]):
        layout = phase(t)
        off = 70000 + 1000*t
        before = {m: p.state() for m,p in policies.items()}
        cap,ordinary,focal = window(seed,layout,off,C["deployment"],initial)
        tasks = ordinary + focal
        played = play(tasks,initial,policies)
        worlds = {r["id"]: p for r,p in tasks}
        public = [(r["id"], r["point"]["atoms"]) for r,p in tasks if p is not None]
        logs, proposals = {}, {}
        omit_id = omitted = None
        for m in ADAPTIVE:
            actor, model, past = policies[m], models[m], history[m]
            pre = clone(model) if m=="decision" else None
            ready = [(r,a["results"][m]) for (r,p),a in zip(tasks,played,strict=True)
                     if p is not None and not all(a["results"][m]["req"])]
            rounds, fresh = [], []
            for k in range(min(len(ready), C["deployment"]["diagnoses_per_arm"])):
                s = choose(ready,actor,origin.origin,past+fresh,model,t,public,m)
                target = s["chosen"]["id"]
                j = next(j for j,(r,_) in enumerate(ready) if r["id"]==target)
                r,done = ready.pop(j)
                if m=="decision" and omit_id is None and target!=s["reader"]:
                    omit_id = k
                event = diagnose(r,done,s["chosen"],worlds[target],initial,actor,t)
                fb = model.receive(event,s["chosen"]["expect"])
                fresh.extend(learn_receipts(event,"current",origin.origin,t))
                draft,_ = suggest(model,past+fresh,fresh,t,"calibrated")
                label = tuple(x["label"] for x in fb)
                expected = next(recipe for result,_,recipe in s["preanswer"] if result==label)
                assert expected == code(draft), (seed,t,m,target,expected,code(draft))
                rounds.append(dict(selection=s,event=event,feedback=fb,witnessed_draft=code(draft)))
            q,_ = suggest(model,past+fresh,fresh,t,"calibrated")
            if m=="decision" and omit_id is not None:
                omitted = without_answer(pre,past,[x["event"] for x in rounds],omit_id,origin.origin,t)
            past.extend(fresh)
            logs[m], proposals[m] = rounds, q
        candidates = {m: policies[m].rewrite(r) for m,r in proposals.items() if r is not None}
        omission = omit_id is not None and code(omitted)!=code(proposals["decision"])
        shadow = policies["decision"].rewrite(omitted) if omission and omitted is not None else None
        val = None
        adopted = {m: False for m in ADAPTIVE}
        if candidates or omission:
            vcap,n,f = window(seed,layout,off+300,C["adoption"],initial)
            arms = {}
            for m,actor in candidates.items():
                arms[m+"/before"] = policies[m]
                arms[m+"/candidate"] = actor
            if omission:
                arms["decision/before"] = policies["decision"]
            if shadow is not None:
                arms["decision/without"] = shadow
            result = play(n+f,initial,arms)
            for m in candidates:
                adopted[m] = keep(result,m)
            val = dict(capture=vcap,played=result,
                       candidates={m:p.state() for m,p in candidates.items()},
                       shadow=shadow.state() if shadow else None)
        for m in candidates:
            if adopted[m]:
                policies[m] = candidates[m]
        life.append(dict(cycle=t,layout=layout,before=before,capture=cap,played=played,practice=logs,
                         proposals=proposals,omission=dict(index=omit_id,proposal=omitted,differs=omission),
                         validation=val,adopted=adopted,after={m:p.state() for m,p in policies.items()}))
    held = {}
    for layout, off in (("old",80000),("shift",81000)):
        cap,n,f = window(seed,layout,off,C["held"],initial,True)
        held[layout] = dict(capture=cap,played=play(n+f,initial,policies))
    return dict(seed=seed,source=e["seed"],style=style,replicate=rep,macro=macro,scope=scope,
                original_rule=proposal,initial=origin.state(),life=life,held=held,
                final={m:q.state() for m,q in policies.items()})


def counts(z):
    totals = Counter(lives=1)
    def panel(name, cap, played):
        runs = [a for x in played for a in x["results"].values()]
        totals.update({name+"_tasks":len(played),name+"_runs":len(runs),
                       name+"_prefix_steps":sum(r["steps"] for k in ("ordinary","searches") for r in cap[k]),
                       name+"_suffix_steps":sum(r["steps"] for r in runs)})
    for x in z["life"]:
        totals["cycles"] += 1
        panel("deployment",x["capture"],x["played"])
        for m,r in x["practice"].items():
            steps = sum(q["run"]["steps"] for p in r for q in p["event"]["grid"][1:])
            totals.update({m+"_packets":len(r),m+"_tests":3*len(r),m+"_test_steps":steps})
        if x["validation"]:
            v = x["validation"]
            panel("adoption",v["capture"],v["played"])
            shadow = [q["results"]["decision/without"] for q in v["played"] if "decision/without" in q["results"]]
            totals.update(shadow_runs=len(shadow),shadow_steps_included=sum(e["steps"] for e in shadow))
    for e in z["held"].values():
        panel("held",e["capture"],e["played"])
    return totals


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def put(p, z):
    with p.open("x",encoding="utf8") as f:
        json.dump(z,f,indent=2,allow_nan=False)


def work(q):
    z = case(*q)
    with (OUT/"data"/f'{z["seed"]}.json.gz').open("xb") as raw:
        with gzip.open(raw,"wt",encoding="utf8",compresslevel=3) as f:
            json.dump(z,f,separators=(",",":"),allow_nan=False)
    return counts(z)


def main():
    OUT.mkdir()
    (OUT/"data").mkdir()
    inputs = json.loads((V268/"run1/start.json").read_bytes())["pins"]
    assert all(sha(p)==v for p,v in inputs.items())
    files = [HERE/n for n in ("MODEL.md","contract.json","questions.py","experiment.py","test_questions.py")]
    queue = [(i,m,r) for i,m in sources() for r in range(C["replicates"])]
    pins = {**inputs,**{str(p):sha(p) for p in files}}
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),pins=pins,queue=queue))
    totals=Counter()
    h=time.perf_counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,a in enumerate(pool.map(work,queue,chunksize=1),1):
                totals.update(a)
                if j%4==0:
                    print(j,"completed actual lives",round(time.perf_counter()-h,3),flush=True)
        steps=sum(v for k,v in totals.items() if k.endswith("_steps"))
        assert steps<=C["upper_steps"] and all(sha(p)==v for p,v in pins.items())
        n=dict(exit=0,counts=totals,steps=steps,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-h)
        put(OUT/"native.json",n)
        print(json.dumps(n),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),completed_ordered=totals))
        raise


if __name__ == "__main__":
    main()
