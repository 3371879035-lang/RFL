import unittest
from types import SimpleNamespace as S

import run_303
from rfl_live_response import Opening,Reply,Response
from rfl_option_opening import Branch,Menu,OptionActor,Practice


class Ordinary:
    def action(self,t,x,base,prefix):
        return base


class Inherited:
    backbone=Ordinary()

    def action(self,t,x,base,prefix):
        return 1 if t==0 else base


class TestOptions(unittest.TestCase):
    def setUp(self):
        self.o=Opening(0,0,1,(0,2,1))

    def reply(self,i,a,y,other):
        f=Response(Opening(0,0,a,self.o.x),(1,3,2),0,(1,1,0,0))
        return Reply(i,f,y,tuple(other))

    def menu(self,i,first=1):
        return Menu(i,self.o,(
            Branch(1,None),
            Branch(first,None),
            Branch(1,self.reply(i,2,1,(1,1,1,3))),
            Branch(0,None)))

    def test_whole_root_exclusion_is_not_hindsight_best(self):
        facts=(self.menu(17,3),)
        p=Practice(facts,12)
        s=p.evidence[0]
        self.assertEqual(s.scores,((0,1,0,-1),)*3)
        self.assertEqual(s.selected[2],(None,None))
        self.assertEqual(p.tail("live",facts[0].branches[2].reply.frame.first,
                                facts[0].branches[2].reply.frame).action,3)

    def test_real_executable_continuation_can_change_which_first_is_best(self):
        p=Practice((self.menu(1,3),self.menu(2,1)),12)
        self.assertEqual(p.propose("direct_live",self.o)["action"],1)
        self.assertEqual(p.propose("joint_live",self.o)["action"],2)
        self.assertTrue(p.propose("joint_live",self.o)["continue_"])
        self.assertEqual(p.evidence[1].scores[2][2],1)

    def test_early_termination_has_no_imagined_second_decision(self):
        raw=self.menu(2,1)
        dead=Menu(raw.root,raw.opening,(*raw.branches[:2],Branch(0,None),raw.branches[3]))
        p=Practice((self.menu(1,3),dead),12)
        self.assertEqual(tuple(v[2] for v in p.evidence[1].scores),(-1,-1,-1))
        self.assertEqual(p.evidence[1].selected[2],(None,None))

    def test_ordinary_opening_is_an_actual_committed_option(self):
        m=Menu(1,self.o,(Branch(1,None),*(Branch(0,None) for _ in range(3))))
        p=OptionActor(None,(),Inherited(),"joint_live",Practice((m,),12))
        a,note=p.decide(0,self.o.x,0,(),None)
        self.assertEqual(a,0)
        self.assertEqual(note["kind"],"opening")
        self.assertFalse(note["proposal"]["continue_"])
        p0=S(at=S(x=self.o.x),made=1,heat=3,damaged=False,missed=False)
        action,seen=p.decide(1,(1,3,2),1,(p0,),note)
        self.assertEqual(action,1)
        self.assertEqual(seen["kind"],"response")
        self.assertIsNone(seen["read"])

    def test_plan_is_sealed_prior_to_visible_reaction(self):
        p=OptionActor(None,(),Inherited(),"joint_plan",Practice((self.menu(1,3),self.menu(2,1)),12))
        a,note=p.decide(0,self.o.x,0,(),None)
        self.assertEqual(a,2)
        self.assertEqual(note["planned"]["action"],3)
        p0=S(at=S(x=self.o.x),made=0,heat=1,damaged=False,missed=False)
        a,e=p.decide(1,(1,1,2),1,(p0,),note)
        self.assertEqual(a,3)
        self.assertEqual(e["read"],note["planned"])


if __name__=="__main__":
    unittest.main()
