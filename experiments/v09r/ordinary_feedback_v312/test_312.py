import unittest

import numpy as np

import run_312
from rfl_fact_policy_choice_v312 import (Fact,atomic,choose,enter,observations,predictive,readouts,tables)


class OrdinaryFacts(unittest.TestCase):
    def test_success_only_observes_that_program(self):
        v=atomic(dict(case=7,fork={"view":[1,2],"member":1},result=3),3)
        self.assertEqual(v.outcomes,(None,3,None))
        counts,n=observations((v,),3,"all")
        self.assertEqual(n,(0,1,1))
        self.assertEqual((counts.sum(),counts[0,0,23],counts[0,1].sum()),(1,1,0))
        self.assertEqual(observations((v,),3,"no_success")[0].sum(),0)

    def test_observed_success_does_not_become_fake_joint_example(self):
        counts=np.zeros((1,24))
        counts[0,19]=9.
        p=tables(counts,32)
        self.assertAlmostEqual(p[0,3,:].sum(),.925)
        self.assertAlmostEqual(p[0,3,0],.925/4)
        self.assertAlmostEqual(predictive(p)[0,19],.925)
        self.assertEqual(counts[0,:16].sum(),0)

    def test_alternate_success_can_favor_adopting_other_program(self):
        counts=np.zeros((1,24))
        counts[0,23]=12.
        self.assertEqual(choose(tables(counts,32)),1)

    def test_real_full_result_extends_same_root_does_not_double_count(self):
        mem={}
        enter(mem,Fact(1,(2,3),(1,None, None)))
        enter(mem,Fact(1,(2,3),(1,3,2)))
        self.assertEqual(len(mem),1)
        counts,n=observations(tuple(mem.values()),3,"all")
        self.assertEqual(n,(1,0,0))
        self.assertEqual(counts[...,16:].sum(),0)
        self.assertEqual((counts[0,0,7],counts[0,1,6]),(1,1))

    def test_condition_comes_from_real_observable_values(self):
        mem={i:Fact(i,(1 if i<16 else 4,), (1,3) if i<16 else (3,2)) for i in range(32)}
        p,record=readouts(mem,2,{"folds":3,"map_sweeps":32})
        for q in p.values():
            self.assertEqual((q.axis,q.twice,q.read((1,)),q.read((4,))),(0,5,1,0))
        self.assertEqual({m:t["complete"] for m,t in record.items()},{"all":32,"pairs":32,"no_success":32})


if __name__=="__main__":
    unittest.main()
