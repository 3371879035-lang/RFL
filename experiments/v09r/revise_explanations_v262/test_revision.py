from itertools import product
import unittest
from learner import TABLES,Bank,evaluate,make_gate,term,run
from executor import ScopeNet

def fact(k,x,y):
    return dict(id=str(k),atoms=list(x),delta=[y-1],y=y)
def menu(*xs):
    return [dict(id=f"m/{j}",atoms=list(x)) for j,x in enumerate(xs)]

class Unit(unittest.TestCase):
    def test_fixed_threshold_execution_agrees_with_gate_algebra(self):
        a,b=term(0,-1,1),term(1,-1,1)
        for t in TABLES:
            c=make_gate(t,a,b)
            for fl,side in product(range(2),repeat=2):
                s=ScopeNet(dict(aliases=[(c,fl)],branch=side))
                for o in product(range(2),repeat=2):
                    self.assertEqual(s.at(o),(evaluate(c,o)^fl)==side)
    def test_live_contradiction_breeds_a_split_that_did_not_exist(self):
        prior=[fact("a",(0,0),0),fact("b",(0,1),0),fact("c",(1,1),2)]
        options=menu((1,0),(1,1))
        # New real-ish opposite sign at x0=1 against old observed repair in the same partition.
        z=fact("m/0",(1,0),0)
        bank=Bank(prior,options,[(0,-1),(1,-1)],True)
        _,lead=bank.ask("m/0")
        d=bank.observe(z,lead)
        self.assertGreater(d["novel_partitions"],0)
        p=next(c for c,(n,e) in bank.graph.items() if n==3)
        self.assertNotEqual(evaluate(p,[1,0]),evaluate(p,[1,1]))
    def test_yoke_gets_identical_chronological_facts_without_calling_service(self):
        prior=[fact("a",(0,0),0),fact("b",(1,1),2)]
        options=menu((0,1),(1,0),(1,1))
        def call(k):
            o=next(o["atoms"] for o in options if o["id"]==k)
            return fact(k,o,2 if o[0] and o[1] else 0)
        z,b=run(prior,options,[(0,-1),(1,-1)],call,3,False)
        def never(k):raise AssertionError("No physical query in a yoke")
        y,_=run(prior,options,[(0,-1),(1,-1)],never,3,True,z["journal"])
        self.assertEqual([g["fact"] for g in y["journal"]],[g["fact"] for g in z["journal"]])
        self.assertTrue(all(not l["revision"]["novel_partitions"] for l in z["journal"]))
    def test_no_factual_directional_disagreement_no_gate(self):
        p=[fact("a",(0,0),0),fact("b",(1,1),2)]
        v=Bank(p,menu((0,0),(1,1)),[(0,-1),(1,-1)],True)
        a,leaders=v.ask("m/1")
        self.assertEqual(v.observe(fact("m/1",(1,1),2),leaders)["novel_partitions"],0)
if __name__=="__main__":unittest.main(verbosity=2)
