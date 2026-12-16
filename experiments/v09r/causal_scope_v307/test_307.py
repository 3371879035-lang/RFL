import unittest
from math import exp

from run_307 import Branch, Pilot, candidates
from rfl_causal_scope import Fact, Hypothesis, ODDS, Paired, Prior, Reading, fact, likelihood, nominate


class Constant:
    def __init__(self,a):
        self.a=a

    def action(self,t,x,a):
        return self.a


class ScopeTest(unittest.TestCase):
    def setUp(self):
        self.x=(0,2,2)
        self.prior={(2,2):Prior(.5)}

    def test_discovered_coordinate_and_cut_are_from_records(self):
        rows=tuple(Fact(i,(0,2 if i<12 else 7,2),2,2 if i<12 else 0) for i in range(24))
        model=Reading(self.prior,rows)
        h=model.local[2,2]
        self.assertEqual((h.cut.axis,h.cut.twice),(1,9))
        self.assertGreater(len(h.support),1)
        same,other=(0,7 if h.side else 2,2),(0,2 if h.side else 7,2)
        self.assertNotEqual(model.read(same,2,2)[2],.5)
        self.assertEqual(model.read(other,2,2)[2],.5)
        self.assertEqual(model.read(same,3,2),(.5,.5,.5))
        self.assertFalse(Reading(self.prior,rows,False).local)

    def test_multiplied_odds_and_single_root(self):
        p=.19
        for j,k in enumerate(ODDS):
            self.assertAlmostEqual((1-p)*exp(likelihood(p,0)[j])+p*exp(likelihood(p,1)[j]),1.)
        model=Reading(self.prior,[Fact(1,(i,0,2),2,2) for i in range(24)])
        self.assertFalse(model.flat or model.local)

    def test_goals_must_still_be_possible_at_the_actual_prefix(self):
        s={"at":{"x":[0,2,1],"t":0,"action":2},"missed":False,"damaged":True}
        self.assertEqual(fact(1,s).lost,0)
        self.assertEqual(candidates({"result":1,"trace":[s]}),())

    def test_real_full_end_not_just_one_step_chooses_replacement(self):
        h=Hypothesis(2,2,None,0,(1.,0.,0.,0.,0.,0.,0.),(1,2),1.)
        read=Reading(self.prior,())
        read.flat[2,2]=h
        a=Fact(3,self.x,2,2)
        b=Fact(3,self.x,0,0)
        self.assertFalse(nominate(read,[Paired(self.x,a,b,(1,2))],True))
        move=nominate(read,[Paired(self.x,a,b,(1,3))],True)[0]
        self.assertEqual((move.tried,move.helped),(0,(3,)))

    def test_two_branch_pilots_use_common_suffix_after_exact_step(self):
        p=Pilot(Branch(Constant(3),Constant(2),1,0))
        q=Pilot(Branch(Constant(3),Constant(2),1,3))
        self.assertEqual([p.decide(t,self.x,1,())[0] for t in range(3)],[3,0,2])
        self.assertEqual([q.decide(t,self.x,1,())[0] for t in range(3)],[3,3,2])


if __name__=="__main__":
    unittest.main()
