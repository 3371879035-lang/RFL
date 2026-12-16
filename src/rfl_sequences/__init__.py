"""Test an explanation at a later, actually visited decision. No fitted weights."""
from dataclasses import dataclass

from rfl_calibration import distance, probability, width


@dataclass(frozen=True)
class Move:
    tick: int
    before: int
    after: int

    def fired(self, anchor, prefix):
        if self.tick >= len(prefix):
            return False
        past = prefix[self.tick].at
        return (anchor.action(past.t, past.x, past.base) == self.before
                and past.action == self.after)


@dataclass(frozen=True)
class Program:
    anchor: object
    moves: tuple[Move, ...]

    def action(self, t, x, base, prefix):
        original = self.anchor.action(t, x, base)
        for i, m in enumerate(self.moves):
            if m.tick == t and m.before == original:
                if all(p.fired(self.anchor, prefix) for p in self.moves[:i]):
                    return m.after
        return original


def losses(run):
    trace = run["trace"]
    return {g: next((t for t, s in enumerate(trace) if s[f]), len(trace)-1)
            for g, f in ((1, "missed"), (2, "damaged")) if not run["result"] & g}


def loci(current, parent, changed, head):
    """A set of temporal, refutable questions from three actual endings and traces."""
    runs = (current, parent, changed)
    first = [losses(r) for r in runs]
    if not any(t > head and (g in first[0] or g in first[1]) for g, t in first[2].items()):
        return []
    c, p, f = [r["trace"] for r in runs]
    widths = width([s["at"]["x"] for tr in (c, p, f) for s in tr])
    options = []
    for k in range(head+1, min(len(c), len(f))):
        x, z = c[k]["at"], f[k]["at"]
        allowed = tuple(a for a in range(4) if a not in (x["action"], z["action"]))
        for g, stop in sorted(first[2].items()):
            if k > stop or not (g in first[0] or g in first[1]):
                continue
            agreement = []
            for i, tr in enumerate((c, p)):
                if g in first[i] and k <= first[i][g] and tr[k]["at"]["action"] == z["action"]:
                    d = distance(tr[k]["at"]["x"], z["x"], widths)
                    agreement.append((i, first[i][g], d))
            rank = (1+sum(1/(1+d+abs(t-stop)) for _, t, d in agreement))/(1+stop-k)
            options.append(dict(tick=k, goal=g, loss_tick=stop, eligible=allowed,
                                recurrent=agreement, attention=rank))
    return options


def pick(items, score, u):
    best = max(map(score, items))
    winners = [x for x in items if score(x) == best]
    return winners[int(u*len(winners))]


def predicted(read, evaluate):
    return .5*(evaluate(read["local"])+evaluate(read["whole"]))


def head_move(book, case, current, parent, tick, n, u):
    c, p = [r["trace"][tick]["at"] for r in (current, parent)]
    options = tuple(a for a in range(4) if a not in (c["action"], p["action"]))
    model = book.predict(case, c["x"], options, n)
    score = {a: predicted(v, lambda w: probability(w, current["result"], parent["result"]))
             for a, v in model.items()}
    a = pick(options, score.__getitem__, u)
    return Move(tick, c["action"], a), score


def composition(book, case, current, parent, changed, head, choices, mode, n, u, v):
    f = changed["trace"]
    if mode == "feedback_locus":
        target = pick(choices, lambda q: q["attention"], u)
    else:
        target = choices[int(u*len(choices))]
    k, g = target["tick"], target["goal"]
    kept = current["result"] | parent["result"] | changed["result"] | g
    options = target["eligible"]
    forecasts = book.predict(case, f[k]["at"]["x"], options, n)
    score = {a: predicted(p, lambda h: sum(v for y, v in enumerate(h) if y & kept == kept))
             for a, p in forecasts.items()}
    a = pick(options, score.__getitem__, v)
    m = Move(k, current["trace"][k]["at"]["action"], a)
    q = Move(k, f[k]["at"]["action"], a)
    return ((m,), (head, q)), dict(target=target, required=kept, forecasts=score)


def single_actions(book, case, current, parent, head, n, u, v):
    """Strong one-edit control: two distinct proposals over all of C's visited sites."""
    ranks = {}
    if c := current["trace"]:
        prior = parent["trace"][head.tick]["at"]["action"]
        for t, s in enumerate(c):
            view = s["at"]
            a0 = view["action"]
            tried = {a0, head.after, prior} if t == head.tick else {a0}
            options = tuple(a for a in range(4) if a not in tried)
            readings = book.predict(case, view["x"], (a0, *options), n)
            good = {a: predicted(p, lambda w: probability(w, current["result"], parent["result"]))
                    for a, p in readings.items()}
            for a in options:
                ranks[Move(t, a0, a)] = good[a]-good[a0]
    moves = list(ranks)
    first = pick(moves, ranks.__getitem__, u)
    moves.remove(first)
    second = pick(moves, ranks.__getitem__, v)
    return ((first,), (second,)), dict(selected=[ranks[first], ranks[second]], options=len(ranks))


def beats(y, others):
    return all(y != x and y & x == x for x in others)


def interaction(c, h, s, j):
    return {g: int(bool(j & g))-int(bool(h & g))-int(bool(s & g))+int(bool(c & g))
            for g in (1, 2)}
