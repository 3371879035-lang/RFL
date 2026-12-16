"""A second, non-spatial physical simulator, with delayed multi-objective feedback."""
from dataclasses import dataclass
from random import Random

from rfl_practice import outcome
from rfl_practice.loop import Case, Receipt

H = 14
COOL, ECO, NORMAL, BOOST = range(4)
FEATURES = ("initial heat", "intake reading", "first work units", "first deadline",
            "next release", "next work announced")


@dataclass(frozen=True)
class Plant:
    initial_heat: int
    intake: int
    cutoff: int
    jobs: tuple
    disturbances: tuple

    def view(self, identity):
        _, due, units = self.jobs[0]
        launch, _, second = self.jobs[1]
        return Case(identity, (self.initial_heat, self.intake, units, due, launch, second), (), H)


def plant(seed, identity, region):
    r = Random(seed * 1000003 + identity)
    # Hidden intake/thermal changes persist in a block, with overlapping visible readings.
    bias = {"A": -1, "B": 2, "C": 0}[region]
    inlet = max(-1, min(3, bias + r.choice((-2, -1, 0, 0, 1, 2))))
    intake = max(0, min(3, inlet + r.choice((-1, 0, 1)) + 1))
    cutoff = r.randrange(6, 10) - int(region == "B")
    heat = r.randrange(1, 5)
    releases = (0, r.randrange(2, 5), r.randrange(5, 8), r.randrange(8, 11))
    jobs = tuple((t, min(H, t+r.randrange(3, 7)), r.randrange(3, 8)) for t in releases)
    tape = tuple((r.randrange(5) < (3 if inlet <= 0 else 1),
                  r.randrange(5) < max(1, inlet),
                  r.randrange(8) == 0) for _ in range(H))
    return Plant(heat, intake, cutoff, jobs, tape)


def baseline(tick, heat, intake, jobs, work, ready):
    if not ready:
        return COOL
    j = ready[0]
    slack = max(1, jobs[j][1] - tick)
    pressure = sum(work[k] for k in ready)
    if (work[j] >= 2 * slack or pressure >= 8) and heat + intake <= 5:
        return BOOST
    if heat >= 5 and slack >= work[j]:
        return ECO
    return NORMAL


class Dispatch:
    def __init__(self, plants):
        self.plants = plants

    def menu(self, case, programme, fragments):
        # Same action algebra across all arms; two-action compositions are from practice.
        options = {(), (COOL,), (ECO,), (NORMAL,), (BOOST,)}
        if len(programme) == 1:
            options.update(programme + (f,) for f in fragments)
        return tuple(sorted(options - {programme}))

    def run(self, case, programme):
        m = self.plants[case.id]
        work = [n for _, _, n in m.jobs]
        heat, integrity, delays = m.initial_heat, True, True
        trace = []
        for t, (sink, friction, short) in enumerate(m.disturbances):
            ready = sorted((i for i, (release, _, _) in enumerate(m.jobs) if release <= t and work[i]),
                           key=lambda i: (m.jobs[i][1], i))
            a = programme[t] if t < len(programme) else baseline(t, heat, m.intake, m.jobs, work, ready)
            job = ready[0] if ready else -1
            rate = (0, 1, 2, 3)[a]
            if short and a == BOOST:
                rate = 2
            amount = min(rate, work[job]) if job >= 0 else 0
            heat = max(0, heat + (-3, -1, 1, 3)[a] - sink + (friction if amount else 0))
            ruin = bool(amount and heat > m.cutoff)
            integrity &= not ruin
            if amount:
                work[job] -= amount
            if any(left and due == t+1 for left, (_, due, _) in zip(work, m.jobs)):
                delays = False
            trace.append((t, a, job, amount, heat, ruin, tuple(work)))
            if not any(work):
                break
        return Receipt(outcome((delays and not any(work), integrity)),
                       tuple(sorted({row[1] for row in trace})), tuple(trace))
