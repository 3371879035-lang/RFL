import unittest
from dataclasses import asdict

from run_293 import StudyArena, gather
from rfl_applicability import Applicable, Memory, Trial, sign
from rfl_decisions import Policy, Visit
from rfl_sequences import Move, Program


class ContextTests(unittest.TestCase):
    def test_same_root_cannot_supply_its_own_tail_confirmation(self):
        r = Trial(17,(0,), (2,), 1,1,3)
        m = Memory.from_trials([r],12)
        self.assertEqual(m.at_later((2,)),(1.,(17,)))
        self.assertEqual(dict(m.revisions),{17:0})
        p = m.at_head((0,))
        self.assertEqual((p.reach,p.head,p.whole,p.tail,p.revised),(1,0,1,0,0))

    def test_no_opportunity_is_not_a_negative_value_observation(self):
        facts = [Trial(4,(0,),None,0,1,1),Trial(5,(1,),None,2,0,0)]
        m = Memory.from_trials(facts,1)
        self.assertEqual(m.later,())
        self.assertEqual(m.at_later((2,)),(0.,()))
        p = m.at_head((0,))
        self.assertEqual((p.reach,p.head,p.revised),(0.,1.,1.))

    def test_value_can_reverse_once_the_second_move_will_be_refused(self):
        facts = [Trial(i,(0,),(1,),1,3,2) for i in (1,2)]
        mem = Memory.from_trials(facts,12)
        p = mem.at_head((0,))
        self.assertEqual(sign(2,3),-1)
        self.assertEqual((p.head,p.whole,p.revised),(1.,-1.,1.))
        moves=(Move(0,2,3), Move(1,2,1))
        a=Applicable(Policy(),moves,"factorized",mem,1)
        b=Applicable(Policy(),moves,"direct_end",mem,1)
        self.assertEqual(a.action(0,(0,),2,()),3)
        self.assertEqual(b.action(0,(0,),2,()),2)
        fired=type("Step",(),{"at":Visit(0,(0,),2,3)})()
        self.assertEqual(a.action(1,(1,),2,(fired,)),2)

    def test_tail_uses_actual_reached_prefix(self):
        facts=[Trial(i,(0,),(1,),1,1,3) for i in (1,2)]
        m=Memory.from_trials(facts,12)
        a=Applicable(Policy(),(Move(0,2,3),Move(1,2,1)),"factorized",m,1)
        self.assertEqual(a.action(0,(0,),2,()),3)
        previous=type("Step",(),{})()
        previous.at=Visit(0,(0,),0,3)
        self.assertEqual(a.action(1,(1,),2,(previous,)),2)
        previous.at=Visit(0,(0,),2,3)
        self.assertEqual(a.action(1,(1,),2,(previous,)),1)

    def test_feedback_requires_complete_true_H_J_and_public_head(self):
        a=StudyArena(29338011)
        r,=a.allocate(0,1,"A")
        base=Policy()
        initial=a.session(r,base).finish().trace[0].at
        first=Move(0,initial.action,(initial.action+1)%4)
        head=Program(base,(first,))
        x=a.session(r,head).finish().trace[1].at
        j=Program(base,(first,Move(1,x.action,(x.action+1)%4)))
        e=[]
        fact,=gather(a,e,j,head,0,dict(training_zones=[["A"]],ordinary_per_zone=1,probe_per_zone=1))
        self.assertEqual([r["kind"] for r in e],["front","run","run","run","feedback"])
        self.assertEqual([r.get("role") for r in e[1:4]],["study_C","study_H","study_J"])
        self.assertEqual(fact.later,x.x)
        self.assertEqual(asdict(fact),e[-1]["trial"])


if __name__=="__main__":
    unittest.main()
