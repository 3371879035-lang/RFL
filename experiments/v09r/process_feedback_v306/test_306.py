import unittest
from itertools import product

import run_306  # Bind the same local source tree as the experiment.
from rfl_adaptive_practice import First, Second
from rfl_live_response import Opening, Response
from rfl_process_feedback import OUTCOMES, Process, StepFact, conditional_tail, read_step
from rfl_revision import PersistentPractice


class ProcessTest(unittest.TestCase):
    def setUp(self):
        self.x=(1,4,3)
        self.old=tuple(StepFact(k,0,self.x,1,(2,0,0)) for k in range(1,9))
        self.new=tuple(StepFact(k,0,self.x,1,(2,0,1)) for k in range(9,17))

    def test_conditional_likelihood_has_unit_mass(self):
        proc=Process(self.old,self.new,n=8)
        rows=[proc.observe(self.x,1,s) for s in product(*OUTCOMES)]
        self.assertAlmostEqual(sum(q["archive"] for q in rows),1.)
        self.assertAlmostEqual(sum(q["alternative"] for q in rows),1.)
        q=proc.observe(self.x,1,(2,0,1))
        self.assertEqual(q["ratios"][:2],(1.,1.))
        self.assertGreater(q["ratios"][2],1.)
        self.assertGreater(q["log_ratio"],0.)

    def test_missing_or_duplicate_roots_do_not_add_evidence(self):
        proc=Process((self.old[0],)*3,self.new,n=8)
        self.assertIsNone(proc.observe(self.x,2,(2,0,1)))
        self.assertIsNone(proc.observe(self.x,1,(2,0,1),exclude=self.old[0].root))
        self.assertEqual(proc.observe(self.x,1,(2,0,1))["old_roots"],(self.old[0].root,))

    def test_actual_trace_fields(self):
        step={"at":{"t":7,"x":list(self.x),"action":2},"made":2,"heat":6,"damaged":True}
        self.assertEqual(read_step(23,step),StepFact(23,7,self.x,2,(2,2,1)))

    def test_same_model_can_take_different_followups(self):
        o=Opening(0,0,3,(0,3,4))
        r=Response(o,(1,4,2),0,(1,1,0,0))
        old=(Second(1,r,1,1,3),Second(1,r,2,1,0))
        new=(Second(2,r,1,1,0),Second(2,r,2,1,3))
        f=(First(1,o,1,1,r),)
        base=PersistentPractice(f,old,(),new,(),n=4,window=4,mode="scoped")
        previous=base.tail("live",o,r)
        self.assertEqual(conditional_tail(base,r,0.),previous)
        self.assertEqual(conditional_tail(base,r,-5.).action,1)
        self.assertEqual(conditional_tail(base,r,5.).action,2)
        self.assertEqual(base.tail("live",o,r),previous)


if __name__=="__main__":
    unittest.main()
