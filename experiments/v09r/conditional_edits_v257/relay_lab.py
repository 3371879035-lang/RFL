"""Fresh executions from the two-service domain. Environment-only code."""
from pathlib import Path
import sys
import numpy as np
from scope import ARMS, BASE, ALWAYS, learn, uses, mixed

HERE = Path(__file__).resolve().parent
V256 = HERE.parent / "construct_and_try_v256"
sys.path.insert(0, str(V256))
from study import plant, schedule, Station
from learner import EvidenceNet, Learner, select_parts, whole_verdict
_NET = None

def obligations(rows):
    return dict(requirements=[v[3] == v[4] for v in rows], raw=rows)

def warmup(h, public):
    global _NET
    if _NET is None:
        _NET = EvidenceNet()
    support, archive, live, slots = public
    model = Learner(_NET, support[:12], "grow")
    env = Station(h)
    ev, programs, investigations = [], [], []
    def job(p, x, s, g, z):
        f = env.deliver(p, x, g, s, z)
        model.see(f)
        if p.layers not in programs:
            programs.append(p.layers)
        ev.append([*f.row(), z, programs.index(p.layers)])
        return f

    def panel(p, q, xs, cfg, phase):
        out = []
        for i, x in enumerate(xs):
            l, r = [], []
            for s in (0, 1, 2):
                g, z = cfg["goals"][phase][i][s], cfg["states"][phase][i][s]
                a, b = job(p, x, s, g, z), job(q, x, s, g, z)
                l.append(a); r.append(b)
            out.append((l, r))
        return out

    for x, s, g, z in archive:
        job(model.deployed, x, s, g, z)
    outcome = None
    opening = []
    live_refs = []
    for t, (x, s, g, z) in enumerate(live):
        old = model.deployed
        f = job(old, x, s, g, z)
        live_refs.append(f.event)
        if not f.failed or len(investigations) >= 4:
            continue
        u = slots[t]
        probe = set()
        for j in range(8):
            (part, xx), _ = model.acquire(probe, u["tie"][j])
            probe.add((part, xx))
            job(old, xx, part + 1, u["pgoal"][j], u["pstate"][j])
        prop, _ = model.nominate(u["nom"])
        loc = [x] + [v for v in u["local"] if v != x][:2]
        local = panel(old, prop, loc, u, 0)
        selected, parts = select_parts(old, prop, [(a, b) for l, r in local for a, b in zip(l, r)])
        exec_panel = model.whole_panel(old, selected, loc, u["whole"])
        trials = panel(old, selected, exec_panel, u, 1)
        exact = [(a, b) for l, r in trials for a, b in zip(l, r)]
        reason, _, _ = whole_verdict(old, selected, exact)
        investigations.append(dict(live=f.event, before=programs.index(old.layers), proposal=programs.index(prop.layers),
            selected=programs.index(selected.layers), parts=parts,
            local=[[a.event, b.event] for l, r in local for a, b in zip(l, r)],
            whole=[[a.event, b.event] for a, b in exact], decision=reason))
        if reason == "supported":
            model.deployed = selected
        if selected == old:
            continue
        evidence = [dict(case=-1-i, x=l[0].x, origin=f"origin/{i}", sides=[0, 1],
                         left=obligations([ev[a.event] for a in l]), right=obligations([ev[b.event] for b in r]))
                    for i, (l, r) in enumerate(trials)]
        if mixed(evidence):
            opening = evidence
            outcome = old, selected
            break
    return dict(events=ev, programs=programs, investigations=investigations, live=live_refs), opening, outcome

def relay_case(seed, family):
    from study import C as V256_C
    h, meta = plant(seed, V256_C["families"].index(family))
    public = schedule(seed)
    contexts = public[0]
    w, initial, found = warmup(h, public)
    record = dict(domain="relay", seed=seed, family=family, contexts=contexts, warmup=w, opening=initial,
                  opened=found is not None, arms={}, evaluation=[], external_plant=h.tolist())
    if found is None:
        return record
    p, q = found
    record["source"] = [p.layers, q.layers]
    r = np.random.default_rng(np.random.SeedSequence([257282, seed]))
    rows = contexts[:12] * 3
    # Shuffle ticket roles without selecting an effect. Each ticket is distinct in its target/state draw.
    rows = r.permutation(rows).tolist()
    case_x = {i:x for i,x in enumerate(rows)}
    setting = {i:(x, r.integers(5,size=3).tolist(), r.integers(2,size=3).tolist()) for i,x in case_x.items()}
    instructions = [dict(query=r.random(3).tolist(), choice=float(r.random()), priority=r.permutation(len(rows)).tolist()) for _ in range(3)]
    bench = Station(h)
    def execute(i, side):
        x, goals, states = setting[i]
        return obligations([list(bench.deliver(found[side],x,goals[s],s,states[s]).row()) + [states[s]] for s in range(3)])
    for arm in ARMS:
        record["arms"][arm] = learn(arm, 4, case_x, warm=initial, rows=list(case_x),
                                     execute=execute, plan=instructions)
    for x in range(16):
        for u in (0, 1):
            i = len(setting)
            setting[i] = (x, [(seed+3*x+s+u)%5 for s in range(3)], [u]*3)
            gates = {"P":BASE,"Q":ALWAYS,**{a:b["final"] for a,b in record["arms"].items()}}
            record["evaluation"].append(dict(case=i, x=x, held=x in contexts[12:],
                                             outcomes={a:execute(i,uses(gate,x)) for a,gate in gates.items()}))
    record["settings"] = setting
    return record
