import unittest

from run_305 import transformed
from dispatch import Plant
from rfl_adaptive_practice import First,Question
from rfl_live_response import Opening
from rfl_revision import Comparison,PersistentPractice,Revision,initial_context


class LearnToReuse(unittest.TestCase):
    def setUp(self):
        self.a=Opening(0,2,3,(0,1,0))
        self.b=Opening(0,2,3,(0,1,4))

    def compare(self,root,x,old,new,a=3):
        k,v=initial_context(x,a)
        return Comparison(root,k,v,old,new)

    def test_same_action_preserves_old_knowledge_only_where_supported(self):
        facts=[self.compare(10,self.a,.9,.1),self.compare(11,self.b,.1,.9)]
        reader=Revision(facts,1)
        self.assertAlmostEqual(reader.read(*initial_context(self.a,3))[0],.1)
        self.assertAlmostEqual(reader.read(*initial_context(self.b,3))[0],.9)
        self.assertEqual(reader.read(*initial_context(self.b,0))[0],.5)

    def test_old_knowledge_can_be_restored_by_new_contrary_results(self):
        early=self.compare(1,self.a,.10,.90)
        late=self.compare(2,self.a,.90,.10)
        self.assertGreater(Revision((early,),1).read(*initial_context(self.a,3))[0],.5)
        self.assertLess(Revision((early,late),1).read(*initial_context(self.a,3))[0],.5)

    def test_old_archive_is_not_destroyed_or_counted_as_a_current_answer(self):
        old=First(4,self.a,1,3,None)
        fail=First(5,self.a,1,0,None)
        p=PersistentPractice([old],[],[fail],[],[self.compare(9,self.a,.1,.9)],12,12,"scoped")
        s,_=p.opening_values(self.a)
        self.assertLess(s[3].mean,0.)
        self.assertTrue((4,3) in p.a and (5,3) in p.a)
        read=p.reads(Question(5,self.a,3,None))
        self.assertEqual(read["old"],None)  # No new, different root testing this answer.
        old_only=PersistentPractice([old],[],[],[],[],12,12,"recent")
        self.assertGreater(old_only.opening_values(self.a)[0][3].mean,0.)

    def test_excluded_root_never_votes_in_its_own_comparison(self):
        reads=[self.compare(10,self.a,.99,.01),self.compare(11,self.a,.01,.99)]
        fresh=Revision(reads,6)
        w,source,_=fresh.read(*initial_context(self.a,3),exclude=10)
        self.assertGreater(w,.9)
        self.assertEqual(source,(11,))

    def test_physics_shift_changes_actual_cutoff_not_public_intake(self):
        p=Plant(1,2,6,(),())
        q=transformed(p,"thermal_change")
        self.assertEqual(q.cutoff,4)
        self.assertEqual(q.intake,p.intake)
        self.assertIs(transformed(p,"ordinary"),p)
        s=Plant(2,1,6,(),())
        self.assertIs(transformed(s,"thermal_change"),s)


if __name__=="__main__":
    unittest.main()
