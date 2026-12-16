from collections import Counter
from math import log
import unittest

import run_301
from rfl_consequence_scope import BaselineVisit,Reference
from rfl_inquiry import Query
from rfl_path_feedback import Donors,Effect,HeadWithPath,Receipt,observed,trust
from rfl_scope_learning import Context,EditKey,Fact,Scope


class PathFeedback(unittest.TestCase):
    def setUp(self):
        self.u=EditKey(0,1,2)
        self.ctx=Context(self.u,(0,3),(0,))
        self.fact=Fact(3,self.ctx,1,1,False)

    def test_no_terminal_gain_does_not_mask_real_then_cancelled_motion(self):
        old=dict(trace=[dict(made=m,heat=h) for m,h in [(2,3),(1,2),(1,2)]])
        new=dict(trace=[dict(made=m,heat=h) for m,h in [(1,1),(2,2),(1,2)]])
        p=observed(self.fact,old,new)
        self.assertEqual((p.path.immediate,p.path.later),((-1,-1),(0,0)))
        self.assertEqual(p.path.mode("work_flow"),(-1,0))
        self.assertEqual(p.fact.actual,p.fact.nominal)

    def test_censor_is_neither_zero_nor_an_invented_suffix(self):
        a=dict(trace=[dict(made=1,heat=3)])
        b=dict(trace=[dict(made=1,heat=2),dict(made=2,heat=1)])
        p=observed(self.fact,a,b)
        self.assertEqual(p.path.mode("heat_flow"),(-1,None))

    def test_donors_different_observed_paths_change_same_marginal(self):
        n=[Receipt(Fact(i,self.ctx,1,3,False),Effect((1,0),(1,0))) for i in range(10)]
        f=[Receipt(Fact(i,self.ctx,1,0,False),Effect((1,0),(0,0))) for i in range(10,20)]
        d=Donors((*n,*f))
        self.assertGreater(d.likelihood((1,2,1),"work_flow",(1,1))[3],1.)
        self.assertLess(d.likelihood((1,2,1),"work_flow",(1,0))[3],1.)
        self.assertEqual(d.likelihood((1,2,1),"initial",(1,1)),(1.,)*4)

    def test_path_law_differs_without_a_future_label_in_the_action_read(self):
        shared=Fact(9,self.ctx,1,3,False)
        h=[Receipt(shared,Effect((1,0),(1,0)))]
        d=Donors(tuple(Receipt(Fact(i,self.ctx,1,3,False),Effect((1,0),(1,0))) for i in range(10))
                 +tuple(Receipt(Fact(i,self.ctx,1,0,False),Effect((1,0),(0,0))) for i in range(10,20)))
        r=Reference([BaselineVisit(99,0,1,self.ctx.x,(0,),0),
                     BaselineVisit(10,0,1,self.ctx.x,(0,),1)],12)
        head=HeadWithPath(Scope((),(shared,),12),r,h,d,"flow",Counter())
        all_,stats=head.laws(self.ctx)
        self.assertGreater(all_["work_flow"][1][3],all_["terminal"][1][3])
        self.assertAlmostEqual(all_["work_flow"][0][3],all_["terminal"][0][3])
        self.assertEqual(stats["work_flow",1]["paired_references"],(9,))
        self.assertEqual(head.probe(Query(99,self.ctx,1,1.))["values"],
                         head.probe(Query(99,self.ctx,2,1.))["values"])

    def test_actual_reply_can_reverse_which_view_is_trusted(self):
        s=Counter()
        _ ,pre=trust("initial",s)
        self.assertEqual(pre,(.5,.5))
        s["terminal"]+=log(.75)
        s["initial"]+=log(.25)
        _,post=trust("initial",s)
        self.assertAlmostEqual(post[0],.75)
        self.assertAlmostEqual(post[1],.25)


if __name__=="__main__":
    unittest.main()
