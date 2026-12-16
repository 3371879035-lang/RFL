from copy import deepcopy
from random import Random
from unittest import TestCase, main

from study_rehearsal import K,P,F

A,B = ((),True), ((5,),True)


class Parent:
    def at(self,point):
        return A


def example():
    lab = K.Feedback((A,B),{5:"actual historical word"})
    diary = P.Experience()
    for k in range(24):
        diary.observe(dict(atoms=(k,)),dict(chosen=[[],True],req=[True,True]))
    for k in range(4):
        x = (k,)
        p = lab.forecast(x,A,B,70)
        lab.observe(f"p/{k}",0,x,A,B,((False,True),(True,True)),p,"practice")
    return lab,diary


class ReadyToTest(TestCase):
    def test_negative_prospective_value_can_still_buy_a_real_test(self):
        lab,memory = example()
        x = (2,)
        raw = dict(id="trial",at=58,point=dict(atoms=x))
        q = F.nominate(lab,memory,Parent(),[(raw,None)],True,Random(1),128)
        view = q[-1]
        self.assertLess(view["present_advantage"],0)
        self.assertGreater(view["expected_revision"],0)
        self.assertEqual(view["completed_current_both"],0)
        self.assertEqual(q[0][-1]["b"],B)

    def test_hypothetical_outcomes_only_read_not_write(self):
        lab,memory = example()
        old_pair, ordinary = deepcopy(dict(lab.index)),deepcopy(memory.ordinary)
        p = dict(id="pre",at=12,point=dict(atoms=(12,)))
        F.nominate(lab,memory,Parent(),[(p,None)],True,Random(1),128)
        self.assertEqual(dict(lab.index),old_pair)
        self.assertEqual(memory.ordinary,ordinary)

    def test_an_adverse_real_rehearsal_can_refresh_a_real_hypothesis(self):
        lab,_=example()
        self.assertFalse(F.claims(lab,1))
        x=(28,)
        p=lab.forecast(x,A,B,85)
        fact, opened = lab.observe("genuine adverse",1,x,A,B,((True,True),(False,True)),p,"practice")
        self.assertEqual(fact["y"],0)
        self.assertIsNotNone(opened)
        rhs=next(r for r in F.claims(lab,1) if r["a"]==A and r["b"]==B)
        self.assertNotIn("genuine adverse",rhs["support"])
        self.assertEqual(rhs["gate"],lab.gates[(A,B)])

    def test_no_actual_successful_evidence_no_blind_new_word(self):
        lab=K.Feedback((A,B),{5:"past action"})
        raw=dict(id="pre",at=6,point=dict(atoms=(3,)))
        self.assertFalse(F.eligible(lab,Parent(),[(raw,None)]))
        good,_=example()
        self.assertFalse(F.eligible(good,Parent(),[(dict(id="ended",point=None),None)]))


if __name__=="__main__":
    main()
