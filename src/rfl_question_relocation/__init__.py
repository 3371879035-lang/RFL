"""Use actual failed menus to choose where to acquire the next counterexample."""
from rfl_policy_context import Credit
from rfl_recurrence import measurement

PASS=4  # Do not start this option; let its actual parent continue.
MENU=(0,1,2,3,PASS)


class EntryCredit(Credit):
    def options(self,view,proposal,goal,exclude=None):
        return tuple(e for a in MENU if a!=proposal
                     if (e:=self.evidence(view,proposal,goal,a,exclude)) is not None)


def missing(goals,results):
    if results is None:
        return None
    return min((goals&~y).bit_count() for y in results)


def allocate(order,observed,limit):
    """For the same price, move the question toward still-unresolved actual attempts."""
    planned=tuple(order[:limit])
    def priority(root):
        m=observed[root]
        # Missing followup is unknown, not a fictitious failed four-action menu.
        return (1,0) if m is None else ((2,m) if m else (0,0))
    active=tuple(sorted(order,key=priority,reverse=True)[:limit])
    return planned,active


def entry_view(x,prefix,e):
    return (*x,*(measurement(prefix[-1]) if prefix else (0,0,0,0)),e["prior"])
