import unittest

from run_296 import C,StudyArena,execute,ask,question_sets
from rfl_applicability import Applicable,Memory
from rfl_decisions import Policy
from rfl_scope_learning import Context,EditKey,Fact,OneTest,Scope,Scoped,Belief
from rfl_sequences import Move


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.k=EditKey(1,2,3)
        self.x=Context(self.k,(1,2,3),(1,0))

    def test_repeated_old_positive_can_be_revised_by_new_actual_loss(self):
        o=tuple(Fact(i,self.x,1,3,True) for i in range(40))
        before=Scope(o,(),12)
        self.assertAlmostEqual(before.consult(self.x).mean,.5)
        new=tuple(Fact(i,self.x,3,1,False) for i in range(40,42))
        after=Scope(o,new,12)
        self.assertLess(after.consult(self.x).mean,0)
        self.assertTrue(self.k in after.keys())

    def test_real_differences_in_prefix_change_similarity_not_prohibit(self):
        f=Fact(11,self.x,0,1,True)
        q=Scope((f,),(),12)
        other=Context(self.k,self.x.x,(0,0))
        self.assertGreater(q.consult(other).mean,0)
        self.assertLess(q.consult(other).mean,q.consult(self.x).mean)

    def test_information_is_experiment_value_not_signed_task_reward(self):
        a=Belief((1/3,1/3,1/3),(),())
        b=Belief((1/3,1/3,8+1/3),(),())
        self.assertAlmostEqual(a.mean,0)
        self.assertGreater(a.information,b.information)
        self.assertAlmostEqual(b.information,0)

    def test_scope_does_not_always_reduce_action(self):
        p=Policy()
        a=Applicable(p,(Move(8,2,1),Move(11,2,3)),"factorized",Memory.from_trials([],12),3)
        ctx=Context(self.k,self.x.x,(0,0))
        old=Scoped(p,a.moves,a,Scope((),(),12))
        new=Scoped(p,a.moves,a,Scope((),(Fact(7,ctx,1,3,False),),12))
        self.assertEqual(old.action(1,ctx.x,2,()),2)
        self.assertEqual(new.action(1,ctx.x,2,()),3)

    def test_physical_rehearsal_is_on_receiving_program_with_actual_prefix(self):
        arena=StudyArena(29616995)
        r,=arena.allocate(77,1,"A")
        p=Policy()
        a=Applicable(p,(Move(7,2,3),Move(8,2,0)),"factorized",Memory.from_trials([],12),3)
        logs=[]
        y=execute(arena,logs,r,a,"control")
        f=y["trace"][2]["at"]
        k=EditKey(2,f["action"],(f["action"]+1)%4)
        old,other=question_sets(a,y,{k})
        self.assertTrue(any(x.key==k for x,_ in old))
        self.assertFalse(any(x.key==k for x,_ in other))
        z=execute(arena,logs,r,OneTest(p,a.moves,a,k),"tested")
        self.assertEqual(y["trace"][:2],z["trace"][:2])
        self.assertEqual(y["trace"][2]["at"]["x"],z["trace"][2]["at"]["x"])
        self.assertNotEqual(y["trace"][2]["at"]["action"],z["trace"][2]["at"]["action"])

    def test_budget_caps_every_new_episode(self):
        a=len(C["arms"])
        z=len(C["zones"])
        bound=z*(C["ordinary_each"]+5*C["whole_each"]*a+C["future_each"]*a
            +3*C["recheck_each"]*a+C["held_each"]*(4+2*a))+a*C["extra_max"]
        self.assertEqual(bound*14*C["expected_sources"]*C["repeats"],C["max_physical_steps"])


if __name__=="__main__":
    unittest.main()
