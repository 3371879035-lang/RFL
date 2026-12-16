"""Turn actual paired feedback about one edit into an executable conditional program."""
from dataclasses import dataclass
from itertools import combinations

ARMS = ("grown", "fixed2", "exact", "random_grown")
BASE = (0, ())
ALWAYS = (0, (0,))

def uses(program, x):
    mask, keys = program
    return int(x & mask in keys)

def contrast(left, right):
    a, b = left["requirements"], right["requirements"]
    return (
        [i for i, (p, q) in enumerate(zip(a, b)) if not p and q],
        [i for i, (p, q) in enumerate(zip(a, b)) if p and not q],
    )

def compare(case, x, programs, execute, origin):
    lp, rp = programs
    l, r = uses(lp, x), uses(rp, x)
    left = execute(case, l)
    right = execute(case, r)
    return dict(case=case, x=x, origin=origin, sides=[l, r], left=left, right=right)

def mixed(pairs):
    repairs = losses = False
    for p in pairs:
        improve, worse = contrast(p["left"], p["right"])
        repairs |= bool(improve)
        losses |= bool(worse)
    return repairs and losses

def separators(good, bad):
    masks = {0}
    for d in sorted({p ^ n for p in good for n in bad}):
        n = d.bit_length()
        nxt = {m for m in masks if m & d}
        nxt.update(m | (1 << k) for m in masks if not m & d for k in range(n) if (d >> k) & 1)
        masks = {m for m in nxt if not any(a != m and a & m == a for a in nxt)}
    return sorted(masks, key=lambda m: (m.bit_count(), m))

@dataclass(frozen=True)
class Rule:
    mask: int
    good: tuple
    bad: tuple
    coverage: int

    def state(self, x):
        key = x & self.mask
        return 1 if key in self.good else 0 if key in self.bad else -1

    def program(self):
        return (self.mask, self.good) if self.good else BASE

class Evidence:
    def __init__(self):
        self.plus = {}
        self.minus = {}
        self.visits = {}

    def add(self, pair):
        a, b = pair["sides"]
        if a == b:
            return
        l, r = (pair["left"], pair["right"]) if a == 0 else (pair["right"], pair["left"])
        gained, lost = contrast(l, r)
        x, origin = pair["x"], pair["origin"]
        self.visits[x] = self.visits.get(x, 0) + 1
        if lost:
            self.minus.setdefault(x, origin)
        if gained and not lost:
            self.plus.setdefault(x, origin)

    def shape(self):
        return set(self.plus) - set(self.minus), set(self.minus)

    def rules(self, kind, width):
        good, bad = self.shape()
        if kind == "exact":
            masks = [(1 << width) - 1]
        elif kind == "fixed2":
            masks = [sum(1 << j for j in ss) for k in range(3) for ss in combinations(range(width), k)]
        else:
            masks = separators(good, bad)
        all_rules = []
        for m in masks:
            neg = {x & m for x in bad}
            pos = {x & m for x in good} - neg
            all_rules.append(Rule(m, tuple(sorted(pos)), tuple(sorted(neg)), sum((x & m) in pos for x in good)))
        n = max(r.coverage for r in all_rules)
        return [r for r in all_rules if r.coverage == n]

    def sources(self):
        return dict(plus=sorted(self.plus.items()), minus=sorted(self.minus.items()),
                    contested=sorted(self.plus.keys() & self.minus.keys()))

def choose(seq, u):
    return seq[int(u * len(seq))]

def acquisition(available, context, memory, rules, random, u):
    scores = []
    for k in available:
        x = context[k]
        forecast = [r.state(x) for r in rules]
        # The fraction is a probe heuristic, not a calibrated probability of effect.
        v = sum(0.5 if a == -1 else a for a in forecast) / len(forecast)
        scores.append((round(2 * v * (1 - v), 10), k, forecast))
    mx = max(s[0] for s in scores)
    candidates = [s for s in scores if (s[0] > 0 if random and mx > 0 else s[0] == mx)]
    if not random or mx == 0:
        few = min(memory.visits.get(context[k], 0) for _, k, _ in candidates)
        candidates = [s for s in candidates if memory.visits.get(context[s[1]], 0) == few]
    return choose(candidates, u)

def learn(arm, width, context, warm, rows, execute, plan):
    # Only public start attributes, matched execution receipts, and public budgets enter.
    # Each ticket is removed after use. Ledger origins identify exact, paid events.
    mem = Evidence()
    for p in warm:
        mem.add(p)
    available = list(rows)
    deployed = BASE
    waves = []
    for i, slots in enumerate(plan):
        repairs = []
        trials = []
        asks = []
        for j, u in enumerate(slots["query"]):
            kind = "grown" if arm == "random_grown" else arm
            rules = mem.rules(kind, width)
            gini, ticket, belief = acquisition(available, context, mem, rules, arm == "random_grown", u)
            available.remove(ticket)
            x = context[ticket]
            p = compare(ticket, x, (BASE, ALWAYS), execute, f"probe/{i}/{j}")
            asks.append(dict(pair=p, masks=[r.mask for r in rules], forecasts=belief, disagreement=gini,
                             supports_before=mem.sources()))
            mem.add(p)
        options = mem.rules(kind, width)
        best = min(r.mask.bit_count() for r in options)
        hypothesis = choose([r for r in options if r.mask.bit_count() == best], slots["choice"])
        candidate = hypothesis.program()
        prior_effects = mem.sources()
        priority = {k: rank for rank, k in enumerate(slots["priority"])}
        panel = []
        good, bad = mem.shape()
        for j in range(3):
            def order(k):
                x = context[k]
                a, b = uses(deployed, x), uses(candidate, x)
                changed = int(a != b)
                # Require support and try to falsify borrowed context. Hard cases are part
                # of the experiment, not excuses for skipping it.
                new_use = int(b and not a and x not in good)
                witness = int(b and not a and x in good)
                protection = int(a and not b and x in bad)
                wanted = [new_use, witness, protection][j]
                return (wanted, changed, int(x not in {context[q] for q in panel}), -priority[k])
            ticket = max(available, key=order)
            available.remove(ticket)
            panel.append(ticket)
            p = compare(ticket, context[ticket], (deployed, candidate), execute, f"whole/{i}/{j}")
            inc, dec = contrast(p["left"], p["right"])
            repairs.append((inc, dec))
            trials.append(p)
        positive = any(inc for inc, _ in repairs)
        harmed = any(dec for _, dec in repairs)
        changed = bool(any(uses(candidate, x) != uses(deployed, x) for x in range(1 << width)))
        decision = "unchanged" if not changed else "counterexample" if harmed else "keep" if positive else "unwitnessed"
        after = candidate if decision == "keep" else deployed
        waves.append(dict(before=deployed, proposed=candidate, after=after, hypothesis=hypothesis.mask,
                          hypothesis_options=[r.mask for r in options], supports=prior_effects, asks=asks,
                          whole=trials, transitions=repairs, decision=decision))
        deployed = after
        for p in trials:
            mem.add(p)
    return dict(waves=waves, final=deployed, evidence=mem.sources())
