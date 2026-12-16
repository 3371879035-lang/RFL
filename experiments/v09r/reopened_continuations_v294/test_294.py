import unittest

from run_294 import C,StudyArena,rooted,execute
from rfl_applicability import Applicable, Memory, Trial
from rfl_decisions import Policy, Visit
from rfl_reopen import Flexible, Probe, choose, context, remaining
from rfl_sequences import Move, Program


class ReopeningTests(unittest.TestCase):
    def test_real_repeated_miss_live_at_earlier_point(self):
        self.assertEqual(remaining(3,1,1),2)
        self.assertEqual(remaining(1,1,1),0)
        self.assertEqual(remaining(3,1,2),0)

    def test_witness_compared_all_three_options(self):
        def r(c,h,j,a):
            return Probe(5,(0,),(0,0,1),2,3,c,h,j,a)
        self.assertTrue(r(0,1,1,3).supports)
        self.assertFalse(r(0,1,1,2).supports)
        self.assertFalse(r(3,1,1,3).supports)
        self.assertFalse(r(2,1,1,1).supports)

    def test_uniform_uses_same_uninformed_draw(self):
        x=(2,0)
        cases=[Probe(i,x,context(x,2),2,0,1,1,1,3) for i in range(10)]
        cases.extend(Probe(i,x,context(x,2),2,3,1,1,1,0) for i in range(10,20))
        data=choose(x,2,(0,3),(), "open_feedback",51,12)
        self.assertEqual(data[0],data[1])
        informed,off,_=choose(x,2,(0,3),cases,"open_feedback",51,12)
        uniform,ref,_=choose(x,2,(0,3),cases,"open_uniform",51,12)
        self.assertEqual((uniform,ref,off),(data[0],data[0],data[0]))
        self.assertEqual(informed,0)

    def test_new_continuation_is_conditional_on_real_head(self):
        src=Policy()
        m = (Move(0,2,3),Move(1,2,1))
        memory=Memory.from_trials([Trial(i,(0,),(1,),1,1,3) for i in range(2)],12)
        a=Applicable(src,m,"factorized",memory,2)
        x=(1,)
        notes=tuple(Probe(i,x,context(x,2),2,0,1,1,1,3) for i in range(5))
        open_=Flexible(src,m,a,notes)
        old=type("Step",(),{"at":Visit(0,(0,),2,3)})()
        unarmed=type("Step",(),{"at":Visit(0,(0,),2,2)})()
        self.assertEqual(open_.action(1,x,2,(old,)),0)
        self.assertEqual(open_.action(1,x,2,(unarmed,)),2)
        self.assertEqual(open_.action(1,x,2,()),2)

    def test_real_pair_and_new_action_share_prefix(self):
        a=StudyArena(29450991)
        root,=a.allocate(1,1,"A")
        p=Policy()
        logs=[]
        cr=execute(a,logs,root,p,"C")
        h=Move(0,cr["trace"][0]["at"]["action"],(cr["trace"][0]["at"]["action"]+1)%4)
        hr=execute(a,logs,root,Program(p,(h,)),"H")
        o=hr["trace"][2]["at"]["action"]
        t=Move(2,o,(o+1)%4)
        q=Program(p,(h,t))
        jr=execute(a,logs,root,q,"J")
        fact=rooted(q,cr,hr,jr)
        alt=Move(2,o,(o+2)%4)
        alt_run=execute(a,logs,root,Program(p,(h,alt)),"N")
        self.assertEqual(jr["trace"][:2],alt_run["trace"][:2])
        self.assertEqual(fact.later,tuple(alt_run["trace"][2]["at"]["x"]))
        self.assertEqual((jr["trace"][2]["at"]["action"],alt_run["trace"][2]["at"]["action"]),(t.after,alt.after))

    def test_cost_ceiling_includes_complements_and_whole(self):
        a=len(C["arms"])
        z=len(C["zones"])
        life=(2*z*C["ordinary_each"]+3*z*C["main_queries_each"]+(1+a)*C["extra_max"]
             +7*C["whole_each"]*z*a+C["future_each"]*z*a+3*C["recheck_each"]*z*a
             +C["held_each"]*z*(1+a))
        self.assertEqual(life*C["expected_histories"]*C["repeats"]*14,C["max_physical_steps"])


if __name__=="__main__":
    unittest.main()
