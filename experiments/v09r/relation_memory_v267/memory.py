"""Read real historical cells in the direction needed by the current decision."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent
V266=HERE.parent/"continuing_revision_v266"
sys.path.insert(0,str(V266))
from revision import plan,infer
from effect_memory import compare,pieces
C=json.loads((HERE/"contract.json").read_bytes())
ARMS=C["arms"]

class Ledger:
    def __init__(self):
        self.events={}
    def deposit(self,event):
        assert event["id"] not in self.events
        self.events[event["id"]]=event
    def older_pairs(self,fresh,cycle):
        request=sorted({(plan(a["from"]),plan(a["to"])) for a in fresh if a["y"]==2})
        result=[]
        for e in self.events.values():
            if e["cycle"]>=cycle:continue
            before=plan(e["current"])
            for a,b in request:
                # Its directly filed row is already in the actual ordinary memory.
                if before==a:continue
                r=compare(e,a,b)
                if r is not None:result.append(r)
        return result

def infer_cycle(ledger,forward,fresh,cycle,kind):
    simple=infer(forward,cycle)
    reverse=ledger.older_pairs(fresh,cycle) if kind=="relations" else []
    actual=infer(forward+reverse,cycle) if reverse else simple
    changed=pieces(simple)!=pieces(actual)
    return actual,dict(forward=simple,reverse=reverse,changed=changed)
