"""Use the observed consequence of a paid question to change how to look for the next one."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V276 = HERE.parent / "reach_feedback_allocation_v276"
sys.path.insert(0, str(V276))
from route_feedback import ArrivalMemory, Context
from local_head import choose_side


def observed_discrimination(x, table, row, revision):
    """Effect of the obtained categorical answer on the pre-answer choice, not on its score."""
    mass = matched = evidence = 0.
    y = row["y"]
    for h, cells, _, w in table:
        s = int(choose_side(h, x))
        p = (cells[s][y] + 1) / (sum(cells[s]) + 3)
        mass += w * s
        evidence += w * p
        matched += w * p * s
    post = matched / evidence
    structural = bool(revision["opened"] or revision["new_support"])
    return dict(prior=mass, with_result=post, observation_probability=evidence,
                structural=structural, usefulness=max(abs(post - mass), int(structural)))


class DelayedMemory:
    def __init__(self):
        self.witnesses = defaultdict(dict)

    def observe(self, context, action, origin, value):
        roots = self.witnesses[context, action]
        before = roots.get(origin)
        best = max(0. if before is None else before, value)
        roots[origin] = best
        return before, best

    def read(self, context, action):
        roots = self.witnesses.get((context, action), {})
        return sum(roots.values()) / (1 + len(roots)), len(roots)


def conduct(roots, expose, moves, advance, goal, geometry, context, epoch,
            instant, delayed, budget, questions, depth, ask):
    items, nodes, frontier, edges, answers, links = [], [], [], [], [], {}
    attention, opened = Counter(), Counter()
    asked = set()

    def enter(pair, r, d):
        raw, state = pair
        x = expose(state)
        target = bool(goal(raw))
        k = len(nodes)
        available = list(moves(state)) if d < depth and not target else []
        nodes.append(dict(index=k, depth=d, root=r, raw=raw, reading=x,
                          context=context(x), goal=target, distance=geometry(x), moves=available))
        items.append(pair)
        frontier.extend((k, a) for a in available)
        opened[r] += target
        return k

    for r, pair in enumerate(roots):
        enter(pair, r, 0)

    def rank(edge):
        i, a = edge
        n = nodes[i]
        p, count = instant.predict(n["context"], a)
        b, extra = delayed.read(n["context"], a) if delayed is not None else (0., 0)
        load = attention[n["root"]] + int(opened[n["root"]] > 0)
        den = (1 + n["distance"]) * (1 + load)
        tie = (n["depth"], i, a)
        full = -round((p + (1 - p) * b) / den, 12), tie
        base = -round(p / den, 12), tie
        return (p, count, b, extra, load), full, base

    for part in range(questions):
        stop = budget * (part + 1) // questions
        while frontier and len(edges) < stop:
            ranks = {g: rank(g) for g in frontier}
            base = min(ranks, key=lambda g: ranks[g][2])
            chosen = min(ranks, key=lambda g: ranks[g][1])
            i, a = chosen
            raw, state = items[i]
            n = nodes[i]
            j = enter(advance(raw, state, a, len(edges)), n["root"], n["depth"] + 1)
            origin = (epoch, nodes[n["root"]]["raw"]["id"])
            instant.observe(n["context"], a, origin, nodes[j]["goal"])
            p, roots_seen, b, delays_seen, load = ranks[chosen][0]
            edge = dict(parent=i, child=j, action=a, without_delay=base, p1=p,
                        immediate_roots=roots_seen, bonus=b, delayed_roots=delays_seen, attention=load)
            links[j] = edge
            edges.append(edge)
            frontier.remove(chosen)

        result = ask([(k, x) for k, x in enumerate(items) if k not in asked])
        if result is None:
            continue
        k, answer = result
        root = nodes[k]["root"]
        asked.add(k)
        attention[root] += 1
        opened[root] -= nodes[k]["goal"]
        credit = []
        if delayed is not None and k in links:
            origin = (epoch, nodes[root]["raw"]["id"])
            ancestor = links[k]["parent"]
            d = 1
            while ancestor in links:
                e = links[ancestor]
                ctx = nodes[e["parent"]]["context"]
                value = answer["discrimination"]["usefulness"] / (1 + d)
                before, after = delayed.observe(ctx, e["action"], origin, value)
                credit.append(dict(child=ancestor, more_steps=d, credit=value, previous=before, kept=after))
                ancestor = e["parent"]
                d += 1
        answers.append(dict(index=k, block=part, paid_at_question=len(edges), root=root,
                            credits=credit, **answer))
    return dict(roots=len(roots), steps=len(edges), nodes=nodes, edges=edges,
                hit=[x["index"] for x in nodes if x["goal"]]), answers
