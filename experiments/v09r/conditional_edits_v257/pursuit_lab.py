"""The same applicability learner on stateful pursuit. No pursuit code inside scope.py."""
from copy import copy
from pathlib import Path
import importlib.util
import sys
import numpy as np
from scope import ARMS, BASE, ALWAYS, uses, compare, learn, mixed

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parent / "overnight_five_arm_v198" / "world.py"
MAPS = HERE.parent / "spatial_feedback_v178" / "evidence_prepare" / "maps"
spec = importlib.util.spec_from_file_location("pursuit_v257_kernel", KERNEL)
W = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = W
spec.loader.exec_module(W)
BANK = None

def min_distance(points, offsets):
    return np.abs(points[:, None, :] - offsets[None, :, :]).max(2).min(0)

def choice(ob, recent, last, want_flash=False):
    """Fixed common readout, using current observation only. Not a value/feedback model."""
    roads = ob.image[0]
    direction = W.DIR
    dx, dz = direction.T
    step = roads[10 + dz, 10 + dx].astype(bool) & (
        (dx == 0) | (dz == 0) | roads[10, 10 + dx].astype(bool) | roads[10 + dz, 10].astype(bool)
    )
    assert step.any()
    nearby = (ob.monster_positions[ob.monster_visible] - np.asarray(ob.hero)).reshape(-1, 2)
    tz, tx = np.nonzero(ob.image[1])
    targets = np.stack((tx - 10, tz - 10), axis=1)
    initial = np.zeros((1, 2), dtype=int)
    nearest = int(min_distance(nearby, initial)[0]) if len(nearby) else 99
    rep = np.asarray(recent[-5:], dtype=int) - np.asarray(ob.hero, dtype=int)
    def prefer(offsets, eligible, has_flash):
        side = -np.arange(8, dtype=float) * .0001
        side += .07 * (np.arange(8) == last)
        if len(rep):
            side -= .32 * ((rep[:, None, :] == offsets[None, :, :]).all(2)).sum(0)
        if len(targets):
            side -= .65 * min_distance(targets, offsets)
            if has_flash:
                # A flash may pick items along the actual path; no private target locations.
                dx, dz = offsets.T
                for i, (x, y) in enumerate(offsets):
                    length = max(abs(x), abs(y))
                    if length and any(np.any(np.all(targets == (j * offsets[i] // length), axis=1)) for j in range(1, length + 1)):
                        side[i] += 3.
        else:
            side += .08 * np.abs(offsets).sum(1)
        if len(nearby):
            dist = min_distance(nearby, offsets)
            if nearest <= 5:
                side += 2.2 * np.minimum(8, dist) - 6 * (dist <= 1)
            else:
                side += .035 * np.minimum(10, dist) - 6 * (dist <= 1)
        side[~eligible] = -np.inf
        return int(side.argmax())

    a = prefer(direction, step, False)
    if not want_flash:
        return a
    lengths = []
    for x, y in direction:
        reach = 8 if x and y else 10
        lengths.append(next((j for j in range(reach, 0, -1) if roads[10 + j*y, 10 + j*x]), 0))
    offsets = np.array(lengths)[:, None] * direction
    b = prefer(offsets, ob.legal[8:], True)
    dw, df = (min_distance(nearby, np.stack((direction[a], offsets[b])))).tolist() if len(nearby) else [None, None]
    public = dict(treasure_visible=bool(len(targets)), nearest_visible=None if nearest == 99 else nearest,
        walks=int(step.sum()), intended_flash_distance=int(lengths[b]), walk_to_threat=dw, flash_to_threat=df)
    x = sum((1 << j) * bit for j, bit in enumerate((public["treasure_visible"], nearest <= 6,
             step.sum() >= 5, lengths[b] >= 8, dw is not None and df < dw)))
    return a, b + 8, int(x), public

def fork(e):
    w = copy(e)
    for n in ("hero", "treasures", "treasure_alive", "buffs", "buff_ready", "monsters"):
        setattr(w, n, getattr(e, n).copy())
    w.trajectory = list(e.trajectory)
    return w

def actual_step(w, a):
    ob, f = w.step(a)
    return ob, [int(a), *map(int, ob.hero), int(f.pickup), int(f.buff_pickup), bool(f.captured), bool(f.completed)]

def starts(seed, phase, count):
    records, alive = [], {}
    for i in range(count):
        # By construction train uses the first eight maps. All reporting episodes are odd.
        episode = i if phase == "train" else 2 * i + 1
        world = W.World(BANK, seed, phase, episode)
        ob = world.observe()
        recent = [ob.hero]
        traj = []
        last = -1
        for _ in range((i % 4) * 4):
            a = choice(ob, recent, last)
            ob, event = actual_step(world, a)
            traj.append(event)
            recent.append(ob.hero); last = a
            if world.done:
                break
        row = dict(start=i, episode=episode, map=int(world.map_id), mode=int(world.mode),
            terminal=bool(world.done), at=int(world.t), hero=list(map(int, ob.hero)), prefix=traj)
        if not world.done:
            a, b, x, public = choice(ob, recent, last, want_flash=True)
            row.update(x=x, walk=a, flash=b, public=public)
            alive[i] = (world, ob, recent, last, row)
        records.append(row)
    return records, alive

def pursuit_case(seed, settings):
    global BANK
    if BANK is None:
        BANK = W.MapBank(MAPS)
    prefix, can_work = starts(seed, "train", settings["training_starts"])
    source = list(can_work)[:settings["shared_prefix_pairs"]]
    report = dict(domain="pursuit", seed=seed, starts=prefix, opening=[], opened=False,
                  arms={}, held_starts=[], evaluation=[])
    horizon = settings["horizon"]
    def makecaller(pool):
        def execute(i, side):
            world, ob, prev, last, row = pool[i]
            sim = fork(world)
            recent = list(prev)
            action = row["flash"] if side else row["walk"]
            trace = []
            for step in range(horizon):
                if step:
                    action = choice(ob, recent, last)
                ob, f = actual_step(sim, action)
                trace.append(f)
                recent.append(ob.hero); last = action % 8
                if sim.done:
                    break
            pick = sum(t[3] for t in trace)
            capture, completed = trace[-1][-2:]
            requirements = [not capture and (len(trace) == horizon or completed), pick > 0]
            return dict(requirements=requirements, raw=dict(start=int(i), side=int(side), map=row["map"],
                t=row["at"], start_xy=row["hero"], pickups=pick, captured=capture, steps=len(trace), trace=trace))
        return execute
    task = makecaller(can_work)
    for j, i in enumerate(source):
        x = can_work[i][-1]["x"]
        report["opening"].append(compare(i, x, (BASE, ALWAYS), task, f"origin/{j}"))
    allowed = [i for i in can_work if i not in source]
    report["opened"] = len(allowed) >= 18 and mixed(report["opening"])
    report["budget_eligible"] = len(allowed) >= 18
    if not report["opened"]:
        return report
    ctx = {i: unit[-1]["x"] for i, unit in can_work.items()}
    r = np.random.default_rng(np.random.SeedSequence([257592, seed]))
    plan = [dict(query=r.random(3).tolist(), choice=float(r.random()),
                 priority=r.permutation(allowed).tolist()) for _ in range(3)]
    for arm in ARMS:
        report["arms"][arm] = learn(arm, 5, ctx, warm=report["opening"], rows=allowed,
                                    execute=task, plan=plan)
    report["held_starts"], held = starts(seed, "v257-held-independent", settings["held_attempts"])
    called = makecaller(held)
    gates = {"P":BASE, "Q":ALWAYS, **{arm: report["arms"][arm]["final"] for arm in ARMS}}
    for i, init in held.items():
        x = init[-1]["x"]
        report["evaluation"].append(dict(case=i, x=x, held=True,
            outcomes={a:called(i, uses(g, x)) for a,g in gates.items()}))
    return report
