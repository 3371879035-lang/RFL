import unittest
from math import isclose,log

from run_291 import Arena,Policy,follow,C
from rfl_decisions import Edit
from rfl_retention import Link
from rfl_calibration import Notebook,choose,probability,sigmoid


def receipt(id,goal,action):
    return dict(case=id,result=goal,trace=[
        dict(at=dict(x=(t,3+t),action=action),made=action,heat=3+t-action) for t in range(3)])


class FeedbackCalibrationTests(unittest.TestCase):
    def test_reads_without_unseen_answers(self):
        b=Notebook()
        b.receive(receipt(101,1,1))
        b.receive(receipt(101,1,1))
        b.receive(receipt(102,2,2),1)
        b.receive(receipt(103,3,1),2)
        self.assertEqual(len(b.edges),6)
        preds=b.predict(103,(2,5),(1,2),12)
        for answer in preds.values():
            self.assertAlmostEqual(sum(answer["local"]),1.)
            self.assertAlmostEqual(sum(answer["whole"]),1.)
            for pool in (answer["bridge_roots"],answer["whole_roots"]):
                ids=[root[0] for root in pool]
                self.assertNotIn(103,ids)
                self.assertEqual(len(set(ids)),len(ids))
        self.assertTrue(all(root[1]>=1 for root in preds[2]["whole_roots"]))
        self.assertEqual(b.log_odds,0.)
        self.assertFalse(b.reports)

    def test_actual_likelihood_changes_next_proposed_action(self):
        b=Notebook()
        pred={1:dict(local=(.15,.35,.4,.1),whole=(.03,.02,.05,.9)),
              2:dict(local=(.8,.08,.05,.07),whole=(.01,.01,.01,.97))}
        old=choose(pred,0,0,b,"feedback_trust",.7,.25)
        self.assertEqual((old["adviser"],old["selected"]),("local",1))
        actual=b.observe(pred[old["selected"]],3,100,1)
        self.assertTrue(isclose(actual["after"],log(9)))
        new=choose(pred,0,0,b,"feedback_trust",.7,.25)
        self.assertEqual((new["adviser"],new["selected"]),("whole",2))
        self.assertEqual(new["without_calibration"],1)
        other=choose(pred,0,0,b,"equal_trust",.7,.25)
        self.assertEqual(other["selected"],1)
        b.observe(pred[2],0,101,2)
        self.assertLess(sigmoid(b.log_odds),.5)

    def test_bits_are_comparison_not_reward(self):
        self.assertEqual(probability((.25,)*4,1,2),.25)
        self.assertEqual(probability((.25,)*4,0,0),.75)
        self.assertEqual(Notebook().predict(1,(0,4),(0,),12)[0]["whole"],(.25,)*4)

    def test_calibrates_only_after_real_third_reply(self):
        arena=Arena(29179491)
        root=Policy()
        live=Policy(((Edit(0,2,0,None,0,.2),),))
        refs={live:Link(root,None,0,(0,"unit"),())}
        strategy,_=follow(arena,arena.allocate(10000,38,"B"),arena.allocate(10100,8,"B"),
                           live,refs,{},{},"feedback_trust",29179491,0,C)
        asked={}
        past={}
        baseline=0.
        for e in strategy["extra"]:
            if e["kind"]=="third_question":
                self.assertEqual(e["plan"]["log_odds"],baseline)
                self.assertNotIn(e["case"],past)
                self.assertEqual(e["selected"],e["plan"]["selected"])
                asked[e["case"]]=e
            if e["kind"]=="run" and e["role"]=="third_replay":
                self.assertIn(e["case"],asked)
                past[e["case"]]=e["result"]
            if e["kind"]=="third_answer":
                w=e["trust"]
                self.assertEqual(w["result"],past[w["case"]])
                self.assertEqual(w["before"],baseline)
                baseline=w["after"]
        self.assertTrue(asked)
        self.assertEqual(strategy["trust"]["after"],baseline)


if __name__=="__main__":
    unittest.main()
