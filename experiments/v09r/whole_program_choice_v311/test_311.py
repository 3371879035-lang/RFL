import unittest
from types import SimpleNamespace

from run_311 import Portfolio
from rfl_whole_program_choice_v311 import Case,Choice,questions,training


class Driver:
    def __init__(self,actions):
        self.actions=actions
        self.calls=[]

    def act(self,t,x,base,prefix):
        self.calls.append((t,prefix))
        return self.actions[t],None


def observed(t,h):
    return SimpleNamespace(at=SimpleNamespace(x=(t,h)),made=1,heat=h-1,damaged=False,missed=False)


class ProgramChoiceTests(unittest.TestCase):
    def test_condition_fits_real_root_pair_and_validates_leave_root_out(self):
        rows=[Case(j,(1,2),(1,3)) for j in range(3)]
        rows.extend(Case(j,(1,8),(3,1)) for j in range(3,6))
        f,g,s=training(rows)
        self.assertEqual((f.read((1,2)),f.read((1,8))),(0,0))
        self.assertEqual((g.axis,g.twice,g.read((1,2)),g.read((1,8))),(1,10,1,0))
        self.assertGreater(s[1],s[0])

    def test_losing_a_goal_is_not_a_win(self):
        self.assertEqual(Case(2,(1,2),(1,2,3,1)).effects(),(0,-1,1,0))

    def test_one_program_selected_at_disagreement_and_continued(self):
        r=Portfolio((),Choice(1))
        left,right=Driver((0,2,1)),Driver((0,3,0))
        r.programs=left,right
        self.assertEqual(r.act(0,(0,3,3),1,())[0],0)
        self.assertIsNone(r.fork)
        actual=(observed(0,3),)
        self.assertEqual(r.act(1,(1,2,3),1,actual)[0],3)
        self.assertEqual(r.fork["member"],1)
        self.assertEqual(r.fork["actions"],(2,3))
        self.assertEqual(r.act(2,(2,3,3),1,(*actual,observed(1,2)))[0],0)
        self.assertEqual([t for t,_ in left.calls],[0,1])
        self.assertIs(right.calls[1][1],actual)

    def test_choose_question_only_if_fail_and_reachable_unfinished_aim(self):
        def episode(k,y,goals):
            return dict(case=k,result=y,fork=dict(actions=(1,2),view=(0,)*8+(goals,1,2)))
        ordinary={1:episode(1,3,3),2:episode(2,1,1),3:episode(3,1,3)}
        self.assertEqual(questions(ordinary,(),Choice(0),Choice(0),10,12),(3,))

    def test_no_condition_when_same_action_always_preferred(self):
        f,g,_=training(tuple(Case(j,(j,),(2,3)) for j in range(9)))
        self.assertEqual((f,g),(Choice(1),Choice(1)))


if __name__=="__main__":
    unittest.main()
