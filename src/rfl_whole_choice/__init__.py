"""Select among complete, actually tried policies; not among imagined endpoints."""
from dataclasses import dataclass

ROLES=("current","proposed","ungated")


@dataclass(frozen=True)
class Outcome:
    actor: object
    goals: int
    steps: int


class Captured:
    def __init__(self,engine,actor,sink):
        self.engine,self.actor,self.sink=engine,actor,sink

    def finish(self):
        run=self.engine.finish()
        self.sink.append(Outcome(self.actor,run.result,len(run.trace)))
        return run


class PanelTap:
    """Keep the original immutable runtime object for each whole role."""
    def __init__(self,arena,panel):
        self.arena=arena
        self.receipts={r:[] for r in panel}

    def session(self,root,actor,override=None):
        session=self.arena.session(root,actor,override)
        if root not in self.receipts:
            return session
        assert override is None
        return Captured(session,actor,self.receipts[root])

    def complete(self):
        width=len(next(iter(self.receipts.values())))
        assert 1<=width<=len(ROLES) and all(len(x)==width for x in self.receipts.values())
        policies={}
        profiles={}
        steps={}
        for j,role in enumerate(ROLES[:width]):
            column=tuple(r[j] for r in self.receipts.values())
            actor=column[0].actor
            assert all(x.actor is actor for x in column)
            policies[role]=actor
            profiles[role]=tuple(x.goals for x in column)
            steps[role]=sum(x.steps for x in column)
        return policies,profiles,steps


def dominates(first,second):
    """Strict inclusion of achieved goal bits, on every matched physical start."""
    return first!=second and all((a&b)==b for a,b in zip(first,second,strict=True))


def decide(profiles,steps,priority,practice_choice):
    now=profiles["current"]
    eligible=tuple(k for k,v in profiles.items() if k!="current" and dominates(v,now))
    front=tuple(k for k in eligible
                  if not any(dominates(profiles[e],profiles[k]) for e in eligible))
    if not practice_choice:
        pick="proposed" if "proposed" in eligible else "current"
    elif not front:
        pick="current"
    else:
        # Cost distinguishes equal goal profiles only; real ties then use precommit priority.
        groups={}
        for k in front:
            groups.setdefault(profiles[k],[]).append(k)
        preferred=[min(items,key=lambda k:(steps[k],ROLES.index(k))) for items in groups.values()]
        pick=min(preferred,key=priority.index)
    return dict(role=pick,admissible=eligible,frontier=front,profiles=profiles,
                panel_steps=steps,priority=priority)
