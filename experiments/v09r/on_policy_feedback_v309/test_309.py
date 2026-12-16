import unittest
from types import SimpleNamespace

from run_309 import Driver,Probe,Revised,offers
from run_308 import Controller
from rfl_policy_context import Contrast,Credit


class Ordinary:
    def action(self,t,x,base):
        return 2


class Entry:
    def best(self,x,a,g,response):
        return 1,2,.5,(7,)


class Follow:
    def best(self,x,a,g,response):
        return (3 if response[4]>=2 else 1),2,.5,(8,)


def step(t,heat,work):
    return SimpleNamespace(at=SimpleNamespace(x=(t,heat)),made=work,heat=heat+work,
                           damaged=False,missed=False)


class PolicyFeedback(unittest.TestCase):
    def test_single_root_only_nominates_not_applicability(self):
        a=Contrast(1,2,2,1,(0,),0,2)
        b=Contrast(2,2,2,1,(1,),0,2)
        one=Credit((a,),8)
        self.assertIsNone(one.read((0,),2,2))
        self.assertEqual(one.evidence((0,),2,2,1),(1,.5,0.,(1,)))
        two=Credit((a,b),8)
        self.assertEqual(two.validated_changes,2)
        self.assertEqual(two.read((1,),2,2)[0],1)
        self.assertIsNone(two.read((7,),2,2))

    def test_losing_a_goal_is_negative_including_trade(self):
        data=[Contrast(i,2,2,0,(i,),1,2) for i in range(3)]
        b=Credit(data,8)
        self.assertEqual(data[0].effect,-1)
        self.assertIsNone(b.read((1,),2,2))

    def test_intervention_reuses_same_rule_not_same_actions(self):
        p=Controller(Ordinary(),Ordinary(),Entry(),Follow(),"feedback","old")
        incoming=step(0,3,1),step(1,4,3)
        for own,result in ((True,3),(False,2)):
            actor=Driver(Probe(p,Ordinary(),1,3,own))
            self.assertEqual(actor.act(0,(0,3,3),2,())[0],1)
            self.assertEqual(actor.act(1,(1,4,3),2,incoming[:1])[0],3)
            self.assertEqual(actor.act(2,(2,7,3),2,incoming)[0],result)

    def test_revision_substitutes_but_preserves_next_actual_feedback(self):
        class Read:
            def read(self,x,proposal,g):
                return (3,.5,.1,(7,)) if proposal==1 else None
        p=Controller(Ordinary(),Ordinary(),Entry(),Follow(),"feedback","old")
        driver=Driver(Revised(p,Read(),"new"))
        obs=step(0,3,1),step(1,4,3)
        self.assertEqual(driver.act(0,(0,3,3),2,())[0],1)
        v,e=driver.act(1,(1,4,3),2,obs[:1])
        self.assertEqual((v,e["revisions"][0]["proposal"]),(3,1))
        self.assertEqual(driver.act(2,(2,7,3),2,obs)[0],3)

    def test_only_reached_still_alterable_failure_offers(self):
        raw=dict(case=1,result=2,
                 edits=[dict(kind="follow",tick=0,action=1,prior=2,goal=2,state=(2,),response=(3,))],
                 trace=[{"at":{"x":[0,0,0,2],"t":0},"missed":False,"damaged":False}])
        self.assertEqual(offers(raw,{"result":3}),())
        raw["trace"][0]["at"]["x"][-1]=3
        self.assertEqual(offers(raw,{"result":3})[0]["endangered"],1)
        self.assertEqual(offers(dict(raw,result=3),{"result":3}),())


if __name__=="__main__":
    unittest.main()
