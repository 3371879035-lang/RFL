"""Practice and independent keep. No task-specific information enters this loop."""
from dataclasses import asdict, dataclass
from typing import Protocol

from . import Programme, Visible, information, relation, response, value


@dataclass(frozen=True)
class Case:
    id: int
    x: Visible
    base: Programme
    left: int


@dataclass(frozen=True)
class Receipt:
    result: int
    fragments: tuple[int, ...]
    trace: tuple


class Port(Protocol):
    def menu(self, case: Case, programme: Programme, fragments: set[int]) -> tuple[Programme, ...]: ...
    def run(self, case: Case, programme: Programme) -> Receipt: ...


def choice(policy, case):
    return policy.choose(case.x, case.base)


def play(port, events, role, case, programme):
    answer = port.run(case, programme)
    events.append(dict(event="execution", role=role, case=case.id, programme=programme,
                       result=answer.result, fragments=answer.fragments, trace=answer.trace))
    return answer


def ordinary_feedback(book, case, programme, receipt):
    book.observed(case.x, programme, receipt.result, receipt.fragments)


def rounds(port, roots, panel, current, book, mode, rng, bounds):
    # Both shadows use exactly the realized ordinary and diagnostic facts.
    # Neither has or claims the real outcomes of its unexecuted policy.
    shadow = book.copy()
    observed, tried, touched, without = {}, set(), set(), set()
    events = []
    n = pre = 0

    def normal(case):
        action = choice(current, case)
        r = play(port, events, "ordinary", case, action)
        ordinary_feedback(book, case, action, r)
        ordinary_feedback(shadow, case, action, r)
        observed[case.id] = (action, r)

    def compare(case, a, b, role):
        nonlocal n
        actual_a, r = observed[case.id]
        assert a == actual_a
        s = play(port, events, role, case, b)
        key, before, after = book.compared(case.x, a, b, r.result, s.result, s.fragments)
        touched.add(key)
        tried.add(case.id)
        n += 1
        if role == "diagnostic":
            shadow.compared(case.x, a, b, r.result, s.result, s.fragments)
            without.add(key)
        events.append(dict(event="real_pair", role=role, case=case.id, a=a, b=b,
                           c=r.result, t=s.result, previous=asdict(before) if before else None,
                           revised=asdict(after) if after else None, histories=len(book.pairs[key])))

    def diagnostic():
        offers = []
        for case in roots:
            if case.id not in observed or case.id in tried:
                continue
            a, r = observed[case.id]
            if r.result == book.k - 1:
                continue
            for b in port.menu(case, a, book.fragments):
                _, m = book.forecast(case.x, a, b)
                q = response(m)[r.result]
                # Conditional response after an actual failure. Novelty modestly
                # breaks ties without preventing repeat checks of useful guesses.
                merit = sum(p for t, p in enumerate(q) if relation(r.result, t) == 1)
                merit -= sum(p for t, p in enumerate(q) if relation(r.result, t) == -1)
                merit += .25 / (1 + sum(m[r.result]))
                offers.append((merit, case, a, b))
        if not offers:
            return False
        best = max(q[0] for q in offers)
        _, case, a, b = rng.choice([q for q in offers if q[0] == best])
        events.append(dict(event="question", role="diagnostic", case=case.id, a=a, b=b,
                           options=len(offers), observed=tuple(observed), estimate=best))
        compare(case, a, b, "diagnostic")
        return True

    for case in roots[:bounds["early"]]:
        normal(case)
    for _ in range(bounds["early_diagnostic"]):
        if not diagnostic():
            break

    if mode != "failure_only":
        for _ in range(bounds["max_rehearsals"]):
            if n >= bounds["alternatives"]:
                break
            offers = []
            for case in roots[bounds["early"]:]:
                if case.id in observed:
                    continue
                a = choice(current, case)
                for b in port.menu(case, a, book.fragments):
                    if any(relation(c, t) == 1 for _, c, t in book.rows(a, b)):
                        stat = book.forecast(case.x, a, b)
                        info = information(*stat) / case.left if mode == "informed_rehearsal" else None
                        offers.append((case, a, b, stat, info))
            if not offers:
                break
            if mode == "informed_rehearsal":
                score = max(q[-1] for q in offers)
                picked = rng.choice([q for q in offers if q[-1] == score])
            else:
                picked = rng.choice(offers)
            case, a, b, stat, info = picked
            # Freeze the chosen question and both programmes before either executes.
            events.append(dict(event="question", role="rehearsal", case=case.id, a=a, b=b,
                               options=len(offers), observed=tuple(observed), estimate=info,
                               expected_value=value(*stat), row_counts=tuple(map(sum, stat[1]))))
            normal(case)
            compare(case, a, b, "rehearsal")
            pre += 1

    for case in roots[bounds["early"]:]:
        if case.id not in observed:
            normal(case)
    while n < bounds["alternatives"] and diagnostic():
        pass

    candidate = book.propose(current, touched)
    no_rehearsal = shadow.propose(current, without)
    no_partition = book.propose(current, touched, split=False)
    verdict = validate(port, events, panel, current, candidate, no_rehearsal, no_partition)
    return dict(events=events, before=asdict(current), proposed=asdict(candidate),
                without_rehearsal=asdict(no_rehearsal), without_partition=asdict(no_partition),
                practice_count=n, rehearsal_count=pre, validation=verdict), candidate


def validate(port, events, panel, old, candidate, no_rehearsal, no_partition):
    # Run the entire assembled programme on every independent case, even if some actions
    # are unchanged. Do not reuse the training side, stop at first bad row or update book.
    rows = []
    for case in panel:
        a, b = choice(old, case), choice(candidate, case)
        c = play(port, events, "validation_current", case, a).result
        t = play(port, events, "validation_proposal", case, b).result if candidate != old else None
        rows.append(dict(case=case.id, a=a, b=b, c=c, t=t,
                         without_rehearsal=choice(no_rehearsal, case),
                         without_partition=choice(no_partition, case)))
    gains = sum(row["t"] is not None and relation(row["c"], row["t"]) == 1 for row in rows)
    losses = sum(row["t"] is not None and bool(row["c"] & ~row["t"]) for row in rows)
    return dict(kept=gains > 0 and losses == 0, gains=gains, losses=losses, rows=rows)
