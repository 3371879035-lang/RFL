"""Expose dispatch's visited decisions without giving its private dynamics to the head."""
from dataclasses import dataclass, asdict

from dispatch import H, plant, baseline
from rfl_decisions import Visit


@dataclass(frozen=True)
class Step:
    at: Visit
    job: int
    made: int
    heat: int
    damaged: bool
    missed: bool
    remaining: tuple[int, ...]


@dataclass(frozen=True)
class Run:
    result: int
    trace: tuple[Step, ...]


class Dispatch:
    """Track actual steps; a comparison is a paid physical rerun, not a predicted suffix."""
    def __init__(self, seed):
        self.seed = seed
        self.worlds = {}

    def allocate(self, start, count, region):
        cases = range(start, start+count)
        for i in cases:
            self.worlds[i] = plant(self.seed, i, region)
        return tuple(cases)

    def archive(self):
        return {i: asdict(s) for i, s in self.worlds.items()}

    def execute(self, id, policy, override=None, before=None):
        m = self.worlds[id]
        work = [n for _, _, n in m.jobs]
        heat = m.initial_heat
        deadline = intact = True
        steps = []
        for t, (sink, friction, short) in enumerate(m.disturbances):
            ready = sorted((i for i, (release, _, _) in enumerate(m.jobs) if release <= t and work[i]),
                           key=lambda i: (m.jobs[i][1], i))
            job = ready[0] if ready else -1
            next_job = min((start-t for start, _, _ in m.jobs if start > t), default=H+1)
            x = (t, heat, m.intake, max(-2, m.jobs[job][1]-t) if ready else 0,
                 work[job] if ready else 0, len(ready), sum(work[j] for j in ready),
                 next_job, int(deadline)+2*int(intact))
            base = baseline(t, heat, m.intake, m.jobs, work, ready)
            a = policy.action(t, x, base)
            if override and t == override[0]:
                a = override[1]
            site = Visit(t, x, base, a)
            if before is not None:
                before(site)
            rate = a - int(short and a == 3)
            made = min(rate, work[job]) if ready else 0
            heat = max(0, heat + (-3, -1, 1, 3)[a] - sink + (friction if made else 0))
            damaged = bool(made and heat > m.cutoff)
            if made:
                work[job] -= made
            missed = any(left and due == t+1 for left, (_, due, _) in zip(work, m.jobs))
            intact &= not damaged
            deadline &= not missed
            steps.append(Step(site, job, made, heat, damaged, missed, tuple(work)))
            if not any(work):
                break
        return Run((int(deadline and not any(work)) + 2*int(intact)), tuple(steps))
