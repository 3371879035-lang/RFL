import unittest

from run_319 import ScopeReader,question
from run_318 import Case,Effect


def view(heat):
    return (5,heat,heat,1,1,1,2,0,3,0,2)


def observations():
    return [Effect(i,view(1 if i<8 else 6),3,1,3 if i<8 else 0) for i in range(16)]


class TestScope(unittest.TestCase):
    def test_same_action_really_flips_after_conflicting_actual_effects(self):
        m=ScopeReader(observations())
        x,z=view(1),view(6)
        self.assertGreater(m.read(x,3).value,0)
        self.assertLess(m.read(z,3).value,0)
        self.assertEqual(m.choose(x),3)
        self.assertIsNone(m.choose(z))

    def test_no_story_from_unmeasured_or_nonconflicting_facts(self):
        m=ScopeReader(observations()[:8])
        self.assertEqual(m.read(view(1),3).splits,((None,0),))
        self.assertEqual(m.read(view(1),1).value,0.)

    def test_same_partition_not_two_reasons(self):
        m=ScopeReader(observations())
        self.assertEqual(len(m.hypotheses(view(1),3)),2)

    def test_active_question_on_real_action_disagreement_not_unseen_coverage(self):
        m=ScopeReader(observations())
        pool=[Case(50,1,view(1),(),(1,0,None))]
        q,b,r=question(m,pool,2,True)
        self.assertEqual((q.root,b,r.disagreement),(50,3,True))
        self.assertEqual(question(m,pool,2,False)[1],1)
        self.assertGreater(r.info,0.)

    def test_updated_by_real_answer_not_duplicate_root(self):
        m=ScopeReader(observations())
        a=m.read(view(1),3)
        m.add(Effect(80,view(1),3,1,0))
        b=m.read(view(1),3)
        self.assertEqual(b.samples,a.samples+1)
        self.assertLess(b.value,a.value)
        m.add(Effect(80,view(1),3,1,0))
        self.assertEqual(m.read(view(1),3),b)


if __name__=="__main__":
    unittest.main()
